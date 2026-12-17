//! Where a leaf ends, in a form that the ray tracing hardware reads by itself (opacity micromaps): the card of every
//! picture of a leaf is cut into tiny triangles that are leaf, or air, or an edge. Only at an edge a shader has to look
//! at the picture. Trees share them, as all cards of a kind have the same few pictures.

use crate::gpu::{Buffer, Gpu};
use anyhow::Result;
use ash::vk;
use gpu_allocator::MemoryLocation;

/// Every triangle is halved so often along its sides.
pub const LEVEL: u32 = 6;
const TINY: usize = 1 << (2 * LEVEL);
const BYTES: usize = TINY / 4; // two bits each
/// Triangles of a card with 2 columns of corners, then of one with 3: in the order of `Builder::order`.
pub const KINDS: usize = 6;
/// Leaves are cut out at this opacity (live_leaf.rahit).
const EDGE: f32 = 0.45;

/// The corners of a kind of triangle on its card, from 0 to 1 across and along.
fn corners(kind: usize) -> [[f32; 2]; 3] {
    let (left, right, upper) = match kind {
        0 | 1 => (0.0, 1.0, kind == 1),
        2 | 3 => (0.0, 0.5, kind == 3),
        _ => (0.5, 1.0, kind == 5),
    };
    if upper { [[left, 0.0], [right, 1.0], [left, 1.0]] } else { [[left, 0.0], [right, 0.0], [right, 1.0]] }
}

/// The place of a tiny triangle in the order that the hardware wants (the function of the same purpose in the Vulkan
/// specification), from its cell and whether it points up.
fn place(u: u32, v: u32, is_upper: bool) -> usize {
    let all = (1u32 << LEVEL) - 1;
    let w = if is_upper { (!(u + v)).wrapping_sub(1) } else { !(u + v) };
    let b0 = !(u ^ w) & all;
    let t = (u ^ v) & b0;
    let mut f = t;
    for by in [1, 2, 4, 8] {
        f ^= f >> by;
    }
    let b1 = ((f ^ u) & !b0) | t;
    let spread = |mut x: u32| {
        x = (x | x << 8) & 0x00FF_00FF;
        x = (x | x << 4) & 0x0F0F_0F0F;
        x = (x | x << 2) & 0x3333_3333;
        (x | x << 1) & 0x5555_5555
    };
    (spread(b0) | spread(b1) << 1) as usize
}

/// The masks of all four leaves in a picture, for all kinds of triangles. `alpha`: the picture's opacity, with smaller
/// copies not needed.
pub fn cut(texels: &[u8], side: usize) -> Vec<u8> {
    let half = side / 2;
    // How opaque the picture is at least and at most around a texel: sums would hide thin needles.
    let at = |x: i32, y: i32| texels[((y.clamp(0, side as i32 - 1) as usize) * side + x.clamp(0, side as i32 - 1) as usize) * 4 + 3] as f32 / 255.0;
    let cells = 1u32 << LEVEL;
    let mut out = vec![0u8; 4 * KINDS * BYTES];
    for tile in 0..4usize {
        for kind in 0..KINDS {
            let [a, b, c] = corners(kind);
            let mask = &mut out[(tile * KINDS + kind) * BYTES..][..BYTES];
            for v in 0..cells {
                for u in 0..cells - v {
                    for is_upper in [false, true] {
                        if is_upper && u + v + 1 >= cells {
                            continue;
                        }
                        let (x, y) = (u as f32, v as f32);
                        let tiny = if is_upper { [[x + 1.0, y + 1.0], [x, y + 1.0], [x + 1.0, y]] } else { [[x, y], [x + 1.0, y], [x, y + 1.0]] };
                        // its corners in texels of the whole picture
                        let on = tiny.map(|[u, v]| {
                            let (u, v) = (u / cells as f32, v / cells as f32);
                            let p = [0, 1].map(|k| a[k] + (b[k] - a[k]) * u + (c[k] - a[k]) * v);
                            let place = [(tile & 1) as f32 + 0.005 + p[0] * 0.99, (tile >> 1) as f32 + 0.005 + p[1] * 0.99];
                            place.map(|q| q * half as f32 - 0.5)
                        });
                        let (mut low, mut high, mut sum, mut count) = (1.0f32, 0.0f32, 0.0, 0.0);
                        let min = [0, 1].map(|k| on.iter().map(|p| p[k]).fold(f32::MAX, f32::min).floor() as i32);
                        let max = [0, 1].map(|k| on.iter().map(|p| p[k]).fold(f32::MIN, f32::max).ceil() as i32);
                        for ty in min[1]..=max[1] {
                            for tx in min[0]..=max[0] {
                                let value = at(tx, ty);
                                (low, high, sum, count) = (low.min(value), high.max(value), sum + value, count + 1.0);
                            }
                        }
                        let state = if low > EDGE + 0.06 {
                            1 // leaf
                        } else if high < EDGE - 0.06 {
                            0 // air
                        } else if sum / count > EDGE {
                            3 // an edge, rather leaf
                        } else {
                            2 // an edge, rather air
                        };
                        let i = place(u, v, is_upper);
                        mask[i / 4] |= state << (i % 4 * 2);
                    }
                }
            }
        }
    }
    out
}

pub struct Masks {
    pub map: vk::MicromapEXT,
    buffer: Buffer,
}

impl Masks {
    /// `cuts`: of every kind of tree.
    pub fn new(gpu: &Gpu, cuts: &[Vec<u8>]) -> Result<Self> {
        let data: Vec<u8> = cuts.concat();
        let count = (cuts.len() * 4 * KINDS) as u32;
        let triangles: Vec<vk::MicromapTriangleEXT> = (0..count)
            .map(|i| vk::MicromapTriangleEXT { data_offset: i * BYTES as u32, subdivision_level: LEVEL as u16, format: vk::OpacityMicromapFormatEXT::TYPE_4_STATE.as_raw() as u16 })
            .collect();
        let bytes = unsafe { std::slice::from_raw_parts(triangles.as_ptr().cast::<u8>(), std::mem::size_of_val(&triangles[..])) };
        // (both must begin at a multiple of 256 bytes)
        let input = vk::BufferUsageFlags::MICROMAP_BUILD_INPUT_READ_ONLY_EXT;
        let list_at = data.len().next_multiple_of(256);
        let mut both = gpu.create_buffer((list_at + bytes.len() + 256) as u64, input, MemoryLocation::CpuToGpu, "leaf masks")?;
        let shift = (both.addr.next_multiple_of(256) - both.addr) as usize;
        both.mapped()[shift..shift + data.len()].copy_from_slice(&data);
        both.mapped()[shift + list_at..shift + list_at + bytes.len()].copy_from_slice(bytes);
        let (data_at, list_at) = (both.addr + shift as u64, both.addr + (shift + list_at) as u64);
        let usage = [usage(count)];
        let mut info = vk::MicromapBuildInfoEXT::default()
            .ty(vk::MicromapTypeEXT::OPACITY_MICROMAP)
            .flags(vk::BuildMicromapFlagsEXT::PREFER_FAST_TRACE)
            .mode(vk::BuildMicromapModeEXT::BUILD)
            .usage_counts(&usage)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: data_at })
            .triangle_array(vk::DeviceOrHostAddressConstKHR { device_address: list_at })
            .triangle_array_stride(std::mem::size_of::<vk::MicromapTriangleEXT>() as u64);
        let mut sizes = vk::MicromapBuildSizesInfoEXT::default();
        let (call, device) = (gpu.mask_fn.fp(), gpu.device.handle());
        unsafe { (call.get_micromap_build_sizes_ext)(device, vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &mut sizes) };
        let buffer = gpu.create_buffer(sizes.micromap_size, vk::BufferUsageFlags::MICROMAP_STORAGE_EXT, MemoryLocation::GpuOnly, "leaf micromap")?;
        let align = gpu.rt.scratch_alignment.max(256);
        let mut scratch = gpu.create_buffer(sizes.build_scratch_size + align, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::GpuOnly, "leaf mask scratch")?;
        let wanted = vk::MicromapCreateInfoEXT::default().buffer(buffer.raw).size(sizes.micromap_size).ty(vk::MicromapTypeEXT::OPACITY_MICROMAP);
        let mut map = vk::MicromapEXT::null();
        unsafe { (call.create_micromap_ext)(device, &wanted, std::ptr::null(), &mut map) }.result()?;
        info.dst_micromap = map;
        info.scratch_data = vk::DeviceOrHostAddressKHR { device_address: scratch.addr.next_multiple_of(align) };
        gpu.one_time(|cb| {
            unsafe { (call.cmd_build_micromaps_ext)(cb, 1, &info) };
            gpu.memory_barrier(
                cb,
                vk::PipelineStageFlags2::MICROMAP_BUILD_EXT,
                vk::AccessFlags2::MICROMAP_WRITE_EXT,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::MICROMAP_READ_EXT,
            );
        })?;
        for b in [&mut both, &mut scratch] {
            gpu.destroy_buffer(b);
        }
        Ok(Self { map, buffer })
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        unsafe { (gpu.mask_fn.fp().destroy_micromap_ext)(gpu.device.handle(), self.map, std::ptr::null()) };
        gpu.destroy_buffer(&mut self.buffer);
    }
}

pub fn usage(count: u32) -> vk::MicromapUsageEXT {
    vk::MicromapUsageEXT { count, subdivision_level: LEVEL, format: vk::OpacityMicromapFormatEXT::TYPE_4_STATE.as_raw() as u32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tiny_triangle_has_its_own_place() {
        let cells = 1u32 << LEVEL;
        let mut seen = vec![false; TINY];
        for v in 0..cells {
            for u in 0..cells - v {
                for is_upper in [false, true] {
                    if is_upper && u + v + 1 >= cells {
                        continue;
                    }
                    let i = place(u, v, is_upper);
                    assert!(!std::mem::replace(&mut seen[i], true), "{u} {v} {is_upper} shares place {i}");
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
    }
}
