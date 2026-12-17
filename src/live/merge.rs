//! Puts trees together for the graphics card: one tree from close by, or all trees of a square of land as one grove.
//! What rays need for as long as the plants stand ("stay") is kept apart from what is only needed to lay out their
//! leaves ("pass"), which is given back once they are built. Far away, every leaf is then eight bytes.

use super::looks::Look;
use super::treegen::{Bark, Foliage, Grown, Leaf, Limb, Point, Spray};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// `LiveKind` in live.glsl: what the plants of a block do not share.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct KindRecord {
    pub foliage: Foliage,
    pub young: [f32; 3],
    pub transition: f32,
    /// Its foot, where the block begins.
    pub origin: [f32; 3],
    pub look: u32,
    pub leaf_scale: f32,
    /// How its leaves take the renderer's light (looks.rs), and the plant's own tint.
    pub gain: [f32; 3],
    pub seed: u32,
    pub trans: [f32; 3],
    pub pad: u32,
}

/// What a plant looks like: its pictures, its material, and its own tint (0: none).
#[derive(Clone, Copy)]
pub struct Dress {
    pub pictures: u32,
    pub look: Look,
    pub seed: u32,
}

/// `LiveTree` in live.glsl. Addresses are counted from the start of the block's memory, until `at` is called.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, Debug)]
pub struct TreeRecord {
    pub points: u64,
    pub spots: u64,
    pub limbs: u64,
    pub pieces: u64,
    pub kinds: u64,
    /// Eight bytes for each leaf that stands, where they are not worked out anew (live_leaf.rchit).
    pub compact: u64,
    pub shoots: u64,
    pub sprays: u64,
    pub slots: u64,
    pub leaves: u64,
    pub point_count: u32,
    pub piece_count: u32,
    /// Leaves that stand in sprays, then those that do not.
    pub spray_leaves: u32,
    pub leaf_count: u32,
    pub columns: u32,
    pub kind_count: u32,
    pub pad: [u32; 2],
}

impl TreeRecord {
    /// All leaves that stand.
    pub fn cards(&self) -> u32 {
        self.spray_leaves + self.leaf_count
    }
    /// Makes the addresses count from where the two parts have been put. A whole plant has one part: `pass` is ignored.
    pub fn at(mut self, stay: u64, pass: u64) -> Self {
        let whole = self.compact == WHOLE;
        let pass = if whole { stay } else { pass };
        for place in [&mut self.points, &mut self.spots, &mut self.limbs, &mut self.pieces, &mut self.kinds] {
            *place += stay;
        }
        for place in [&mut self.shoots, &mut self.sprays, &mut self.slots, &mut self.leaves] {
            *place += pass;
        }
        self.compact = if whole { 0 } else { self.compact + stay };
        self
    }
    /// What only laying out the leaves needs is gone.
    pub fn without_pass(mut self) -> Self {
        (self.shoots, self.sprays, self.slots, self.leaves) = (0, 0, 0, 0);
        self
    }
}

/// `compact` of a written block whose leaves are worked out anew: it has no compact leaves.
const WHOLE: u64 = u64::MAX;

/// How finely plants are handed over.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Detail {
    /// Metres that a pixel covers where the plants stand.
    pub pixel: f32,
    /// Leaves are thinned out until one covers so many pixels.
    pub leaf_pixels: f32,
    /// Corners across a leaf: 3 fold in the middle, 2 are flat.
    pub columns: u32,
    /// Leaves and limbs are worked out anew where a ray meets them. Otherwise eight bytes are kept of every leaf.
    pub whole: bool,
}

impl Detail {
    pub const FULL: Self = Self { pixel: 0.0, leaf_pixels: 1.0, columns: 3, whole: true };

    /// Only every so many leaves stand (a power of two), and those are larger for it. Always enough to show its shape.
    pub fn leaf_step(&self, foliage: &Foliage, leaves: u32) -> u32 {
        let leaf = foliage.length * (foliage.half_width * 2.0).max(0.25);
        let step = (self.leaf_pixels * self.pixel / leaf.max(0.01)).powi(2).max(1.0);
        let most = (leaves / 48).max(1);
        1 << (step.log2().floor() as u32).min(most.ilog2()).min(8)
    }
    /// Limbs that are thinner than this at their foot are left out (m).
    pub fn thinnest(&self) -> f32 {
        self.pixel * if self.whole { 0.12 } else { 0.3 }
    }
}

/// Plants being put together. Its lists are used again for the next block.
#[derive(Default)]
pub struct Merge {
    points: Vec<Point>,
    spots: Vec<u32>,
    limbs: Vec<Limb>,
    pieces: Vec<u32>,
    shoots: Vec<Point>,
    sprays: Vec<Spray>,
    slots: Vec<u32>,
    leaves: Vec<Leaf>,
    kinds: Vec<KindRecord>,
    columns: u32,
    whole: bool,
}

const SPOT_BITS: u32 = 12;

impl Merge {
    pub fn clear(&mut self, detail: Detail) {
        self.points.clear();
        self.spots.clear();
        self.limbs.clear();
        self.pieces.clear();
        self.shoots.clear();
        self.sprays.clear();
        self.slots.clear();
        self.leaves.clear();
        self.kinds.clear();
        self.columns = detail.columns;
        self.whole = detail.whole;
    }

    /// Adds a plant whose foot stands at `origin` in the block. Returns how many leaves of it stand.
    pub fn add(&mut self, grown: &Grown, bark: Bark, origin: Vec3, dress: Dress, detail: Detail) -> u32 {
        let kind = self.kinds.len() as u32;
        let leaves: u32 = grown.sprays.iter().map(|s| s.leaf_count).sum::<u32>() + grown.leaves.len() as u32;
        let step = detail.leaf_step(&grown.foliage, leaves);
        let thinnest = detail.thinnest();
        let o = origin.to_array();
        let moved = |p: &Point| Point { at: [p.at[0] + o[0], p.at[1] + o[1], p.at[2] + o[2]], radius: p.radius };
        // Limbs that are seen: all of them, where their points are needed for the leaves as well.
        let mut limb_of = vec![u32::MAX; grown.limbs.len()];
        let mut point_of = vec![u32::MAX; grown.limbs.len()];
        for (i, limb) in grown.limbs.iter().enumerate() {
            let points = &grown.points[limb.first_point as usize..][..limb.point_count as usize];
            let seen = points[0].radius >= thinnest;
            if !(seen || self.whole) {
                continue;
            }
            let number = self.limbs.len() as u32;
            assert!(number < 1 << (32 - SPOT_BITS), "a block holds at most a million limbs");
            limb_of[i] = number;
            let first = self.points.len() as u32;
            point_of[i] = first;
            let mut length = 0.0;
            for (k, p) in points.iter().enumerate() {
                if k > 0 {
                    length += Vec3::from(p.at).distance(points[k - 1].at.into());
                }
                let last = (1 << SPOT_BITS) - 1;
                let share = if k + 1 == points.len() { last } else { ((length / limb.length.max(1e-6)) * last as f32).min(last as f32) as u32 };
                self.spots.push(number << SPOT_BITS | share);
                self.points.push(moved(p));
            }
            if seen {
                self.pieces.extend(first..first + limb.point_count - 1);
            }
            self.limbs.push(Limb { first_point: first, level: limb.level | kind << 8, ..*limb });
        }
        // Leaves: every `step`-th, counted through all sprays, so that fewer are always some of those that stood before.
        let mut skip = 0;
        let mut standing = 0;
        for spray in grown.sprays {
            let mut leaf = skip;
            if leaf < spray.leaf_count {
                assert!(spray.leaf_count < 1 << 10 && spray.point_count < 1 << 8, "a spray of at most a thousand leaves");
                let number = self.sprays.len() as u32;
                assert!(number < 1 << 20, "a block holds at most a million sprays");
                // Its shoot: the points of its limb, or a copy of them.
                let limb = grown.limbs.iter().position(|l| l.first_point == spray.first_point);
                let first_point = match limb.map(|l| point_of[l]).filter(|&p| p != u32::MAX && self.whole) {
                    Some(p) => p,
                    None => {
                        let first = self.shoots.len() as u32;
                        self.shoots.extend(grown.points[spray.first_point as usize..][..spray.point_count as usize].iter().map(moved));
                        first
                    }
                };
                self.sprays.push(Spray { first_point, point_count: spray.point_count | kind << 8, ..*spray });
                while leaf < spray.leaf_count {
                    self.slots.push(number << 12 | leaf);
                    leaf += step;
                    standing += 1;
                }
            }
            skip = leaf - spray.leaf_count;
        }
        for leaf in grown.leaves.iter().step_by(step as usize) {
            let mut leaf = *leaf;
            for k in 0..3 {
                leaf.base[k] += o[k];
            }
            leaf.pad0 = f32::from_bits(kind);
            self.leaves.push(leaf);
            standing += 1;
        }
        self.kinds.push(KindRecord {
            foliage: grown.foliage,
            young: bark.young,
            transition: bark.transition,
            origin: o,
            look: dress.pictures,
            leaf_scale: (step as f32).sqrt(),
            gain: dress.look.gain,
            seed: dress.seed,
            trans: dress.look.trans,
            pad: 0,
        });
        standing
    }

    /// Bytes of both parts.
    pub fn sizes(&self) -> (usize, usize) {
        let cards = self.slots.len() + self.leaves.len();
        let stay = std::mem::size_of_val(&self.points[..]) + self.spots.len() * 4 + std::mem::size_of_val(&self.limbs[..]) + self.pieces.len() * 4 + std::mem::size_of_val(&self.kinds[..]) + if self.whole { 0 } else { cards * 8 };
        let pass = std::mem::size_of_val(&self.shoots[..]) + std::mem::size_of_val(&self.sprays[..]) + self.slots.len() * 4 + std::mem::size_of_val(&self.leaves[..]);
        if self.whole {
            (stay + pass, 0)
        } else {
            (stay, pass)
        }
    }

    /// Writes both parts: `stay` for as long as the plants stand, `pass` until they are built. Whole plants keep everything in
    /// `stay`, and `pass` is not used. Both may be memory of the graphics card: they are only written, front to back.
    pub fn write(&self, stay: &mut [u8], pass: &mut [u8]) -> TreeRecord {
        fn put(to: &mut [u8], at: &mut usize, bytes: &[u8]) -> u64 {
            let here = *at as u64;
            to[*at..*at + bytes.len()].copy_from_slice(bytes);
            *at += bytes.len();
            here
        }
        let mut r = TreeRecord { columns: self.columns, kind_count: self.kinds.len() as u32, compact: WHOLE, ..Default::default() };
        let mut a = 0;
        r.points = put(stay, &mut a, bytemuck::cast_slice(&self.points));
        r.spots = put(stay, &mut a, bytemuck::cast_slice(&self.spots));
        r.limbs = put(stay, &mut a, bytemuck::cast_slice(&self.limbs));
        r.pieces = put(stay, &mut a, bytemuck::cast_slice(&self.pieces));
        r.kinds = put(stay, &mut a, bytemuck::cast_slice(&self.kinds));
        let (pass, mut b) = if self.whole {
            (stay, a)
        } else {
            // (the compact leaves follow; the card's compute shader writes them)
            r.compact = a as u64;
            (pass, 0)
        };
        r.shoots = put(pass, &mut b, bytemuck::cast_slice(&self.shoots));
        r.sprays = put(pass, &mut b, bytemuck::cast_slice(&self.sprays));
        r.slots = put(pass, &mut b, bytemuck::cast_slice(&self.slots));
        r.leaves = put(pass, &mut b, bytemuck::cast_slice(&self.leaves));
        if self.whole {
            r.shoots = r.points; // the limbs' own points
        }
        r.point_count = self.points.len() as u32;
        r.piece_count = self.pieces.len() as u32;
        r.spray_leaves = self.slots.len() as u32;
        r.leaf_count = self.leaves.len() as u32;
        r
    }
}
