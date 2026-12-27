//! 256-bit floating-point arithmetic $(-1)^{\text{neg}}\cdot 2^{\text{exp} - 255}\cdot M$
//! for cold root-cancellation reflection (`polygamma_reflection.rs`) and other
//! high-precision cold paths.
//!
//! The proof is in `quad.md`.

use super::{Binary, Root, Rounding, Tables, Wide};

/// 256-bit normalized floating-point value
/// $(-1)^{\text{neg}}\cdot 2^{\text{exp} - 255}\cdot M$ with $M \in [2^{255}, 2^{256})$
/// or $M = 0$.
#[derive(Clone, Copy, Debug)]
pub struct Quad {
    neg: bool,
    exp: i64,
    words: [u64; 4],
}

impl Quad {
    /// Zero.
    pub const ZERO: Self = Self {
        neg: false,
        exp: 0,
        words: [0; 4],
    };

    /// One ($1.0$).
    pub const ONE: Self = Self {
        neg: false,
        exp: 0,
        words: [1 << 63, 0, 0, 0],
    };

    /// Certified 256-bit $\pi$.
    pub const PI: Self = Self::from_parts(false, 1, Tables::PI_QUAD);

    /// Certified 256-bit $\ln 2$.
    pub const LN_2: Self = Self::from_parts(false, -1, Tables::LN_2_QUAD);

    /// Certified 256-bit Euler–Mascheroni constant $\gamma$.
    pub const EULER_GAMMA: Self = Self::from_parts(false, -1, Tables::EULER_GAMMA_QUAD);

    /// Certified 256-bit $\ln\sqrt{2\pi}$.
    const LOG_ROOT_TWO_PI: Self = Self::from_parts(false, -1, Tables::LOG_ROOT_TWO_PI_QUAD);

    /// Exact unsigned integer conversion.
    pub fn from_u64(v: u64) -> Self {
        Self::norm(false, 63, [v, 0, 0, 0, 0])
    }

    /// Exact signed integer conversion.
    pub fn from_i64(v: i64) -> Self {
        if v < 0 {
            Self::from_u64(v.unsigned_abs()).negated()
        } else {
            Self::from_u64(v.cast_unsigned())
        }
    }

    /// Exact finite binary64 conversion.
    pub fn from_f64(v: f64) -> Self {
        if v == 0.0 {
            return Self::ZERO;
        }
        let binade = v.exponent();
        let sig =
            (v.abs().scale(52 - binade).to_bits() & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
        Self::norm(v.is_sign_negative(), binade + 11, [sig, 0, 0, 0, 0])
    }

    /// Construct a normalized `Quad` from certified sign, binary exponent, and
    /// four 64-bit significand words (bit 63 of `words[0]` set, or all zero).
    #[inline]
    pub const fn from_parts(neg: bool, exp: i64, words: [u64; 4]) -> Self {
        Self { neg, exp, words }
    }

    /// Whether the value is zero.
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.words[0] == 0
    }

    /// Binary exponent $e$ with $2^{e} \le |v| < 2^{e + 1}$ for nonzero $v$.
    #[inline]
    pub const fn exponent(self) -> i64 {
        self.exp
    }

    /// Magnitude $|v|$ (leaving zero unchanged).
    #[inline]
    pub const fn abs(self) -> Self {
        Self { neg: false, ..self }
    }

    /// Positive significand scaled into $[1/2, 1)$ (keeping zero unchanged).
    #[inline]
    pub const fn unit_fraction(self) -> Self {
        if self.words[0] == 0 {
            self
        } else {
            Self {
                neg: false,
                exp: -1,
                words: self.words,
            }
        }
    }

    /// Additive inverse (leaving zero unchanged).
    #[inline]
    pub const fn negated(self) -> Self {
        if self.words[0] == 0 {
            self
        } else {
            Self {
                neg: !self.neg,
                ..self
            }
        }
    }

    /// Exact multiplication by $2^{\text{shift}}$ (leaving zero unchanged).
    #[inline]
    pub const fn scale(self, shift: i64) -> Self {
        if self.words[0] == 0 {
            self
        } else {
            Self {
                exp: self.exp + shift,
                ..self
            }
        }
    }

    /// Signed sum with a 64-bit alignment guard word.
    pub fn add(self, rhs: Self) -> Self {
        if self.words[0] == 0 {
            return rhs;
        }
        if rhs.words[0] == 0 {
            return self;
        }
        let (large, small) = if (self.exp, self.words) >= (rhs.exp, rhs.words) {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let shift = large.exp - small.exp;
        if shift >= 320 {
            return large;
        }
        let [l0, l1, l2, l3] = large.words;
        let mut a = [0_u64, l0, l1, l2, l3, 0];
        let mut b = [0_u64; 6];
        let word_off = usize::try_from(shift >> 6).unwrap_or(0);
        let bit_off = u32::try_from(shift & 63).unwrap_or(0);
        for (k, &sw) in small.words.iter().enumerate() {
            if let Some(dst) = b.get_mut(1 + word_off + k) {
                *dst |= sw >> bit_off;
            }
            if bit_off != 0
                && let Some(dst_next) = b.get_mut(2 + word_off + k)
            {
                *dst_next |= sw << (64 - bit_off);
            }
        }
        let sub = large.neg != small.neg;
        let flip = if sub { u64::MAX } else { 0 };
        let mut carry = sub;
        for (aw, &bw) in a.iter_mut().zip(&b).rev() {
            let (s1, c1) = aw.overflowing_add(bw ^ flip);
            let (s2, c2) = s1.overflowing_add(u64::from(carry));
            *aw = s2;
            carry = c1 | c2;
        }
        let [a0, a1, a2, a3, a4, a5] = a;
        if !sub && a0 != 0 {
            Self::norm(large.neg, large.exp + 64, [a0, a1, a2, a3, a4])
        } else {
            Self::norm(large.neg, large.exp, [a1, a2, a3, a4, a5])
        }
    }

    /// Product from the full eight-limb significand multiplication.
    pub fn mul(self, rhs: Self) -> Self {
        if self.words[0] == 0 || rhs.words[0] == 0 {
            return Self::ZERO;
        }
        let mut prod = [0_u64; 8];
        for i in (0..4).rev() {
            let mut carry = 0_u128;
            let wi = u128::from(self.words.get(i).copied().unwrap_or(0));
            for j in (0..4).rev() {
                let wj = u128::from(rhs.words.get(j).copied().unwrap_or(0));
                if let Some(slot) = prod.get_mut(i + j + 1) {
                    let total = wi * wj + u128::from(*slot) + carry;
                    *slot = u64::try_from(total & u128::from(u64::MAX)).unwrap_or(0);
                    carry = total >> 64;
                }
            }
            if let Some(head) = prod.get_mut(i) {
                *head = u64::try_from(carry).unwrap_or(0);
            }
        }
        let [p0, p1, p2, p3, p4, ..] = prod;
        Self::norm(
            self.neg ^ rhs.neg,
            self.exp + rhs.exp + 1,
            [p0, p1, p2, p3, p4],
        )
    }

    /// Integer power by binary exponentiation.
    pub fn pow(mut self, mut p: u64) -> Self {
        let mut acc = Self::ONE;
        while p != 0 {
            if p & 1 != 0 {
                acc = acc.mul(self);
            }
            p >>= 1;
            if p != 0 {
                self = self.mul(self);
            }
        }
        acc
    }

    /// Reciprocal $1/v$ via a binary64 seed and three Newton–Raphson steps.
    pub fn recip(self) -> Self {
        let unit = Self {
            neg: false,
            exp: 0,
            words: self.words,
        };
        let [w0, ..] = unit.words;
        let hi = f64::from(u32::try_from(w0 >> 32).unwrap_or(0)).scale(-31)
            + f64::from(u32::try_from(w0 & 0xffff_ffff).unwrap_or(0)).scale(-63);
        let (mut r, two) = (Self::from_f64(1.0 / hi), Self::from_u64(2));
        for _ in 0..3 {
            r = r.mul(two.add(unit.mul(r).negated()));
        }
        Self {
            neg: self.neg,
            exp: r.exp - self.exp,
            words: r.words,
        }
    }

    /// Square root $\sqrt{v}$ for $v \ge 0$ via a binary64 seed and three
    /// inverse-square-root Newton–Raphson steps.
    pub fn sqrt(self) -> Self {
        if self.words[0] == 0 {
            return Self::ZERO;
        }
        let parity = self.exp & 1;
        let half = self.exp >> 1;
        let unit = Self {
            neg: false,
            exp: parity,
            words: self.words,
        };
        let [w0, ..] = unit.words;
        let hi = (f64::from(u32::try_from(w0 >> 32).unwrap_or(0)).scale(-31)
            + f64::from(u32::try_from(w0 & 0xffff_ffff).unwrap_or(0)).scale(-63))
        .scale(parity);
        let (mut r, three) = (Self::from_f64(1.0 / Root::sqrt(hi)), Self::from_u64(3));
        for _ in 0..3 {
            r = r.mul(three.add(unit.mul(r.mul(r)).negated())).scale(-1);
        }
        unit.mul(r).scale(half)
    }

    /// 256-bit $e^{v}$ via $v = k\ln 2 + 16w$ ($K = 30$, relative error
    /// $< 2^{-250} + |v|\cdot 2^{-253}$ for $|v| \le 10^{9}$).
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Clamped exponent |v| <= 1e9 keeps k well inside i64"
    )]
    pub fn exp(self) -> Self {
        if self.words[0] == 0 {
            return Self::ONE;
        }
        let approx = self.round();
        if approx > 1e9 {
            return Self::ONE.scale(1_500_000_000);
        }
        if approx < -1e9 {
            return Self::ZERO;
        }
        let k = Rounding::round(approx * (1.0 / Tables::LN_2[0])) as i64;
        let w = self
            .add(Self::from_i64(k).mul(Self::LN_2).negated())
            .scale(-4);
        let (mut acc, mut fact) = (Self::ONE, Self::ONE);
        for j in (1_u64..=30).rev() {
            fact = fact.mul(Self::from_u64(j));
            acc = acc.mul(w).add(fact);
        }
        let mut res = acc.mul(fact.recip());
        for _ in 0..4 {
            res = res.mul(res);
        }
        res.scale(k)
    }

    /// 256-bit $\ln(v)$ for $v > 0$ via $2\operatorname{atanh}((m - 1)/(m + 1))$.
    pub fn ln(self) -> Self {
        let exp = self.exp + 1;
        let m = self.unit_fraction();
        let v = Self::ONE.add(m.negated()).mul(Self::ONE.add(m).recip());
        let v2 = v.mul(v);
        let (mut sum, mut pow) = (v, v);
        for k in 1_u64..=86 {
            pow = pow.mul(v2);
            let term = pow.mul(Self::from_u64(2 * k + 1).recip());
            sum = sum.add(term);
            if !term.is_zero() && term.exponent() < sum.exponent() - 265 {
                break;
            }
        }
        Self::from_i64(exp)
            .mul(Self::LN_2)
            .add(sum.scale(1).negated())
    }

    /// 256-bit $(\sin(\pi v), \cos(\pi v))$ for $|v| < 2^{50}$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Integer half-turn count |n| < 2^50 fits exactly in i64"
    )]
    pub fn sin_cos_pi(self) -> (Self, Self) {
        let turns = Rounding::round(self.round()) as i64;
        let frac = self.add(Self::from_i64(turns).negated());
        let (sin_v, cos_v) = frac.mul(Self::PI).sin_cos_rad();
        if (turns & 1) != 0 {
            (sin_v.negated(), cos_v.negated())
        } else {
            (sin_v, cos_v)
        }
    }

    /// 256-bit $(\sin v, \cos v)$ for $|v| < 2^{48}$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Quadrant count |q| < 2^48 fits exactly in i64"
    )]
    pub fn sin_cos_rad(self) -> (Self, Self) {
        let half_pi = Self::PI.scale(-1);
        let quad = Rounding::round(self.mul(half_pi.recip()).round()) as i64;
        let reduced = self.add(Self::from_i64(quad).mul(half_pi).negated());
        let sq = reduced.mul(reduced);
        let (mut s_acc, mut s_term, mut c_acc, mut c_term) =
            (reduced, reduced, Self::ONE, Self::ONE);
        for step in 1_u64..=28 {
            let two_k = 2 * step;
            c_term = c_term
                .mul(sq)
                .mul(Self::from_u64((two_k - 1) * two_k).recip())
                .negated();
            s_term = s_term
                .mul(sq)
                .mul(Self::from_u64(two_k * (two_k + 1)).recip())
                .negated();
            c_acc = c_acc.add(c_term);
            s_acc = s_acc.add(s_term);
            if !c_term.is_zero() && c_term.exponent() < -265 {
                break;
            }
        }
        match quad.rem_euclid(4) {
            0 => (s_acc, c_acc),
            1 => (c_acc, s_acc.negated()),
            2 => (s_acc.negated(), c_acc.negated()),
            _ => (c_acc.negated(), s_acc),
        }
    }

    /// Tangent-number Bernoulli table $|B_{2j}|/(2j)!$ for $j = 1, \dots, 25$.
    pub fn bernoulli_over_fac() -> [Self; 26] {
        let mut table = [Self::ZERO; 26];
        table[1] = Self::ONE;
        for j in 2..=25_usize {
            let mut s = Self::ZERO;
            for k in 1..j {
                let tk = table.get(k).copied().unwrap_or(Self::ZERO);
                let tjk = table.get(j - k).copied().unwrap_or(Self::ZERO);
                s = s.add(tk.mul(tjk));
            }
            if let Some(slot) = table.get_mut(j) {
                *slot = s.mul(Self::from_u64(u64::try_from(2 * j - 1).unwrap_or(1)).recip());
            }
        }
        for (j, slot) in table.iter_mut().enumerate().skip(1) {
            let j_u = u64::try_from(j).unwrap_or(1);
            *slot = slot
                .scale(-2 * i64::try_from(j).unwrap_or(0))
                .mul(Self::from_u64((1_u64 << (2 * j_u)) - 1).recip());
        }
        table
    }

    /// 256-bit $\ln\Gamma(z)$ for $z > 0$ via recurrence to $z \ge 128$ and
    /// 25-term Stirling series (`legendre.py`).
    pub fn lgamma_pos(mut z: Self) -> Self {
        let mut prod = Self::ONE;
        let mut shift_log = Self::ZERO;
        while z.exponent() < 7 {
            prod = prod.mul(z);
            z = z.add(Self::ONE);
            if prod.exponent() > 200 || prod.exponent() < -200 {
                shift_log = shift_log.add(prod.ln());
                prod = Self::ONE;
            }
        }
        shift_log = shift_log.add(prod.ln());
        let b_fac = Self::bernoulli_over_fac();
        let inv_z = z.recip();
        let inv_z2 = inv_z.mul(inv_z);
        let (mut pow, mut fac, mut tail) = (inv_z, Self::ONE, Self::ZERO);
        for (j, &bf) in b_fac.iter().enumerate().skip(1) {
            let j_u = u64::try_from(j).unwrap_or(1);
            if j_u > 1 {
                fac = fac.mul(Self::from_u64((2 * j_u - 3) * (2 * j_u - 2)));
            }
            let mag = bf.mul(fac).mul(pow);
            tail = tail.add(if j & 1 == 0 { mag.negated() } else { mag });
            pow = pow.mul(inv_z2);
        }
        let half = Self::ONE.scale(-1);
        z.add(half.negated())
            .mul(z.ln())
            .add(z.negated())
            .add(Self::LOG_ROOT_TWO_PI)
            .add(tail)
            .add(shift_log.negated())
    }

    /// 256-bit $\psi(z)$ for $z > 0$ via recurrence to $z \ge 128$ and 25-term
    /// Stirling series (`legendre.py`).
    pub fn digamma_pos(mut z: Self) -> Self {
        let mut shift = Self::ZERO;
        while z.exponent() < 7 {
            shift = shift.add(z.recip());
            z = z.add(Self::ONE);
        }
        let b_fac = Self::bernoulli_over_fac();
        let inv_z = z.recip();
        let inv_z2 = inv_z.mul(inv_z);
        let (mut pow, mut fac, mut tail) = (inv_z2, Self::ONE, Self::ZERO);
        for (j, &bf) in b_fac.iter().enumerate().skip(1) {
            let j_u = u64::try_from(j).unwrap_or(1);
            if j_u > 1 {
                fac = fac.mul(Self::from_u64((2 * j_u - 2) * (2 * j_u - 1)));
            }
            let mag = bf.mul(fac).mul(pow);
            tail = tail.add(if j & 1 == 1 { mag.negated() } else { mag });
            pow = pow.mul(inv_z2);
        }
        z.ln()
            .add(inv_z.scale(-1).negated())
            .add(tail)
            .add(shift.negated())
    }

    /// 256-bit $1/\Gamma(z)$ for finite $z$ via `lgamma_pos` and Euler
    /// reflection.
    pub fn rgamma(z: Self) -> Self {
        if z.round() >= 0.5 {
            return Self::lgamma_pos(z).negated().exp();
        }
        let (sin_z, _) = z.sin_cos_pi();
        if sin_z.is_zero() {
            return Self::ZERO;
        }
        let g_ref = Self::lgamma_pos(Self::ONE.add(z.negated())).exp();
        sin_z.mul(Self::PI.recip()).mul(g_ref)
    }

    /// Top 106 significand bits normalized into `Wide` (relative error
    /// $< 2^{-105}$).
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "lo_bits is strictly below 2^53 and converts to f64 without loss"
    )]
    pub fn to_wide(self) -> Wide {
        let [w0, w1, ..] = self.words;
        if w0 == 0 {
            return Wide::new((0.0, 0.0), 0);
        }
        let hi_bits = w0 >> 11;
        let lo_bits = ((w0 & 0x7ff) << 42) | (w1 >> 22);
        let hi = f64::from_bits(0x3ff0_0000_0000_0000 | (hi_bits & 0x000f_ffff_ffff_ffff));
        let lo = (lo_bits as f64).scale(-105);
        let pair = if self.neg { (-hi, -lo) } else { (hi, lo) };
        Wide::new(pair, self.exp)
    }

    /// Round once to nearest binary64 (ties to even), including subnormals,
    /// signed zero, and overflow.
    pub fn round(self) -> f64 {
        let [head, a, b, c] = self.words;
        let sign = u64::from(self.neg) << 63;
        if head == 0 || self.exp < -1075 {
            return f64::from_bits(sign);
        }
        if self.exp > 1023 {
            return f64::from_bits(sign | f64::INFINITY.to_bits());
        }
        let shift = 11 + (-1022 - self.exp).max(0);
        let extended = u128::from(head);
        let significand = extended >> shift;
        let midpoint = 1_u128 << (shift - 1);
        let remainder = extended & (2 * midpoint - 1);
        let round_up = remainder > midpoint
            || (remainder == midpoint && (a | b | c != 0 || significand & 1 != 0));
        let fraction = u64::try_from(significand).unwrap_or(0) + u64::from(round_up);
        let exponent = self.exp.max(-1022);
        f64::from_bits(sign | (((exponent + 1022).cast_unsigned() << 52) + fraction))
    }

    /// Normalize a five-word significand into four words with leading bit 1
    /// (or `ZERO` if all words vanish).
    fn norm(neg: bool, mut exp: i64, raw: [u64; 5]) -> Self {
        let Some(idx) = raw.iter().position(|&w| w != 0) else {
            return Self::ZERO;
        };
        let lz = raw.get(idx).copied().unwrap_or(0).leading_zeros();
        exp -= i64::try_from(idx).unwrap_or(0) * 64 + i64::from(lz);
        let mut words = [0_u64; 4];
        for (slot_idx, slot) in words.iter_mut().enumerate() {
            let cur = raw.get(idx + slot_idx).copied().unwrap_or(0);
            let nxt = raw.get(idx + slot_idx + 1).copied().unwrap_or(0);
            *slot = if lz == 0 {
                cur
            } else {
                (cur << lz) | (nxt >> (64 - lz))
            };
        }
        Self { neg, exp, words }
    }
}
