//! Trees from close by, exactly as TreeGen grows them in its close-up detail: the bark with all its relief, the cards of
//! the inner leaves, and the outer leaves modelled along their outlines. Ray tracing meets their triangles; the hit
//! shaders (live_mesh.glsl) read what TreeGen gave every corner.

use super::merge::Dress;
use super::treegen::Mesh;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// `LiveMesh` in live_mesh.glsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, Debug)]
pub struct MeshRecord {
    pub positions: u64,
    pub attributes: u64,
    pub triangles: u64,
    /// The first triangle of wood, of cards of leaves, of modelled leaves.
    pub first: [u32; 3],
    pub look: u32,
    pub flags: u32,
    pub vertices: u32,
    pub gain: [f32; 3],
    pub seed: u32,
    pub trans: [f32; 3],
    pub pad: [u32; 3],
}

impl MeshRecord {
    /// Triangles of wood, of cut-out leaves, of modelled leaves.
    pub fn counts(&self, total: u32) -> [u32; 3] {
        [self.first[1] - self.first[0], self.first[2] - self.first[1], total - self.first[2]]
    }
    pub fn at(mut self, address: u64) -> Self {
        self.positions += address;
        self.attributes += address;
        self.triangles += address;
        self
    }
}

fn oct(n: [f32; 3]) -> u32 {
    let n = Vec3::from(n).normalize_or(Vec3::Z);
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs());
    let p = if n.z >= 0.0 { [n.x, n.y] } else { [(1.0 - n.y.abs()) * n.x.signum(), (1.0 - n.x.abs()) * n.y.signum()] };
    let q = p.map(|v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 65535.0).round() as u32);
    q[0] | q[1] << 16
}

/// A number as 16 bits (IEEE half precision, rounded to nearest), as the shaders' `unpackHalf2x16` reads it.
fn half(v: f32) -> u32 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mantissa = bits & 0x7F_FFFF;
    if exponent <= 0 {
        // too small for a normal half: as a subnormal one, or nothing
        if exponent < -10 {
            return sign;
        }
        let m = (mantissa | 0x80_0000) >> (1 - exponent);
        return sign | ((m + 0x1000) >> 13);
    }
    if exponent >= 31 {
        return sign | 0x7C00;
    }
    let rounded = ((exponent as u32) << 10 | mantissa >> 13) + ((mantissa >> 12) & 1);
    sign | rounded.min(0x7BFF)
}

#[cfg(test)]
mod tests {
    #[test]
    fn halves_come_back() {
        for v in [0.0f32, 1.0, -2.5, 0.333, 7.75, 1e-5, 0.4999] {
            let h = super::half(v);
            let (s, e, m) = (h >> 15, ((h >> 10) & 31) as i32, (h & 1023) as f32);
            let back = if e == 0 { m / 1024.0 * 2f32.powi(-14) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) } * if s == 1 { -1.0 } else { 1.0 };
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {back}");
        }
    }
}

/// Bytes of a plant's parts, and how many triangles it has.
pub fn size(parts: &[Mesh]) -> (usize, u32) {
    let corners: usize = parts.iter().map(|p| p.positions.len()).sum();
    let triangles: usize = parts.iter().map(|p| p.indices.len()).sum();
    (corners * 24 + triangles * 12, triangles as u32)
}

/// Writes the wood, then the leaves: positions, then what else the corners have, then the triangles. `to` may be memory
/// of the graphics card: it is only written, front to back.
pub fn write(parts: &[Mesh], dress: Dress, to: &mut [u8]) -> MeshRecord {
    let mut at = 0;
    let mut put = |bytes: &[u8]| {
        to[at..at + bytes.len()].copy_from_slice(bytes);
        at += bytes.len();
        at as u64
    };
    let wood: Vec<&Mesh> = parts.iter().filter(|p| !p.is_leaf).collect();
    let leaves: Vec<&Mesh> = parts.iter().filter(|p| p.is_leaf).collect();
    let all: Vec<&Mesh> = wood.iter().chain(&leaves).copied().collect();
    let mut r = MeshRecord { look: dress.pictures, flags: dress.look.flags, gain: dress.look.gain, seed: dress.seed, trans: dress.look.trans, ..Default::default() };
    r.positions = 0;
    let mut end = 0;
    for part in &all {
        end = put(bytemuck::cast_slice(part.positions));
    }
    r.attributes = end;
    for part in &all {
        let mut words = Vec::with_capacity(part.positions.len() * 3);
        for i in 0..part.positions.len() {
            let c = part.colours[i].map(|v| ((v / 4.0).clamp(0.0, 1.0) * 255.0).round() as u32);
            words.extend([oct(part.normals[i]), half(part.uvs[i][0]) | half(part.uvs[i][1]) << 16, c[0] | c[1] << 8 | c[2] << 16 | 255 << 24]);
        }
        end = put(bytemuck::cast_slice(&words));
    }
    r.triangles = end;
    // Cut-out leaves before modelled ones, whichever leaf part they come from.
    let mut base = 0u32;
    let mut lists: [Vec<[u32; 3]>; 3] = Default::default();
    for part in &all {
        let shifted = part.indices.iter().map(|t| t.map(|i| i + base));
        if !part.is_leaf {
            lists[0].extend(shifted);
        } else {
            let split = (part.solid_from as usize).min(part.indices.len());
            let list: Vec<[u32; 3]> = shifted.collect();
            lists[1].extend_from_slice(&list[..split]);
            lists[2].extend_from_slice(&list[split..]);
        }
        base += part.positions.len() as u32;
    }
    r.first = [0, lists[0].len() as u32, (lists[0].len() + lists[1].len()) as u32];
    for list in &lists {
        put(bytemuck::cast_slice(list));
    }
    r.vertices = base;
    r
}
