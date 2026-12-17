//! Where which tree stands. Every place of the land always grows the same tree: its kind, its seed and its size follow
//! from where it is. Kinds that share a country and a landscape share a wood (forests.txt, from TreeGen's catalogue).

use super::treegen::{tree_species, Recipe};
use anyhow::{Context, Result};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

/// Width of a square of land that is planted in one go (m).
pub const CELL: f32 = 32.0;
/// From tree to tree where a wood is dense (m), for trees of middling height.
const SPACING: f32 = 7.2;
/// A wood of one kind is about so wide (m).
const WOOD: f32 = 420.0;

#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub foot: Vec3,
    pub species: u16,
    pub seed: u32,
    /// As a share of the usual height of its kind.
    pub growth: f32,
    /// How high it may get (m).
    pub height: f32,
}

pub struct Wood {
    pub name: String,
    pub members: Vec<u16>,
}

pub struct Land {
    pub species: Vec<String>,
    pub heights: Vec<f32>,
    pub woods: Vec<Wood>,
}

pub fn mix(mut h: u32) -> u32 {
    h = h.wrapping_mul(747796405).wrapping_add(2891336453);
    h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277803737);
    (h >> 22) ^ h
}
fn at(x: i32, z: i32, what: u32) -> u32 {
    mix(x as u32 ^ mix(z as u32 ^ mix(what)))
}
fn share(h: u32) -> f32 {
    (h >> 8) as f32 / 16777216.0
}

/// Smooth noise from 0 to 1.
fn noise(p: Vec2, what: u32) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let f = f * f * (3.0 - 2.0 * f);
    let c = |x: i32, z: i32| share(at(i.x as i32 + x, i.y as i32 + z, what));
    let (a, b) = (c(0, 0) + (c(1, 0) - c(0, 0)) * f.x, c(0, 1) + (c(1, 1) - c(0, 1)) * f.x);
    a + (b - a) * f.y
}

impl Land {
    pub fn new() -> Result<Self> {
        let species = tree_species();
        let heights = species.iter().map(|s| Ok(Recipe::new(s)?.number(c"height")? as f32)).collect::<Result<Vec<_>>>()?;
        let number: HashMap<&str, u16> = species.iter().enumerate().map(|(i, s)| (s.as_str(), i as u16)).collect();
        let mut woods = Vec::new();
        for line in include_str!("forests.txt").lines() {
            let mut parts = line.split('\t');
            let name = parts.next().unwrap_or_default().to_string();
            let members = parts.map(|p| number.get(p).copied().with_context(|| format!("TreeGen has no tree named {p}"))).collect::<Result<Vec<_>>>()?;
            woods.push(Wood { name, members });
        }
        Ok(Self { species, heights, woods })
    }

    /// The wood that grows here, with ragged edges to its neighbours.
    pub fn wood_at(&self, p: Vec2) -> usize {
        let q = p / WOOD + (Vec2::new(noise(p / 95.0, 11), noise(p / 95.0, 12)) - 0.5) * 0.42;
        let home = q.floor();
        let mut best = (f32::MAX, 0);
        for dz in -1..=1 {
            for dx in -1..=1 {
                let (x, z) = (home.x as i32 + dx, home.y as i32 + dz);
                let middle = Vec2::new(x as f32 + 0.15 + 0.7 * share(at(x, z, 21)), z as f32 + 0.15 + 0.7 * share(at(x, z, 22)));
                let d = middle.distance_squared(q);
                if d < best.0 {
                    best = (d, at(x, z, 23) as usize % self.woods.len());
                }
            }
        }
        best.1
    }

    /// How densely trees stand here, from 0 in a clearing to 1.
    fn density(p: Vec2) -> f32 {
        let wide = noise(p / 330.0, 31) * 0.65 + noise(p / 90.0, 32) * 0.35;
        ((wide - 0.27) / 0.16).clamp(0.0, 1.0) * (0.72 + 0.28 * noise(p / 40.0, 33))
    }

    /// The trees of a square of land. `ground` gives the height of the land, or nothing where no tree can stand.
    pub fn plant(&self, cell: (i32, i32), ground: &dyn Fn(f32, f32) -> Option<f32>) -> Vec<Place> {
        let n = (CELL / SPACING).round() as i32;
        let step = CELL / n as f32;
        let mut places = Vec::new();
        for k in 0..n * n {
            // One place in every square of the grid, shifted by chance: never on top of each other, never in rows.
            let (x, z) = (cell.0 * n + k % n, cell.1 * n + k / n);
            let h = at(x, z, 1);
            let p = Vec2::new(x as f32 + 0.06 + 0.88 * share(h), z as f32 + 0.06 + 0.88 * share(mix(h))) * step;
            let density = Self::density(p);
            if share(at(x, z, 2)) >= density {
                continue;
            }
            let wood = &self.woods[self.wood_at(p)];
            // A few kinds of a wood are common, the others scattered.
            let pick = share(at(x, z, 3)).powf(1.5) * wood.members.len() as f32;
            let species = wood.members[(pick as usize).min(wood.members.len() - 1)];
            let usual = self.heights[species as usize];
            // Tall trees need more room than the grid gives.
            if share(at(x, z, 4)) > (15.0 / usual).powi(2).clamp(0.22, 1.0) {
                continue;
            }
            let Some(y) = ground(p.x, p.y) else { continue };
            let growth = 0.72 + 0.44 * share(at(x, z, 5));
            places.push(Place { foot: Vec3::new(p.x, y - 0.06, p.y), species, seed: at(x, z, 6), growth, height: usual * growth });
        }
        places
    }
}
