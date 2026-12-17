//! What `ash` does not know yet of VK_NV_ray_tracing_linear_swept_spheres: round, tapered pieces that rays meet in
//! hardware. A limb is a chain of them.

use crate::gpu::Gpu;
use ash::vk;
use std::ffi::{c_void, CStr};

pub const ROUND_LIMBS: &CStr = c"VK_NV_ray_tracing_linear_swept_spheres";
const FEATURES: vk::StructureType = vk::StructureType::from_raw(1000429008);
const GEOMETRY: vk::StructureType = vk::StructureType::from_raw(1000429009);
const LINEAR_SWEPT_SPHERES: vk::GeometryTypeKHR = vk::GeometryTypeKHR::from_raw(1000429005);
/// `VkPipelineCreateFlags2`: rays may meet such pieces, and leaves with masks (masks.rs).
pub const PIPELINE_FLAGS: u64 = 0x2_0000_0000 | 0x0100_0000;

#[repr(C)]
pub struct RoundLimbFeatures {
    pub ty: vk::StructureType,
    pub next: *mut c_void,
    pub spheres: vk::Bool32,
    pub linear_swept_spheres: vk::Bool32,
}

impl RoundLimbFeatures {
    pub fn on() -> Self {
        Self { ty: FEATURES, next: std::ptr::null_mut(), spheres: vk::FALSE, linear_swept_spheres: vk::TRUE }
    }
}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for RoundLimbFeatures {}

#[repr(C)]
pub struct RoundLimbs {
    ty: vk::StructureType,
    next: *const c_void,
    vertex_format: vk::Format,
    vertex_data: vk::DeviceAddress,
    vertex_stride: vk::DeviceSize,
    radius_format: vk::Format,
    radius_data: vk::DeviceAddress,
    radius_stride: vk::DeviceSize,
    index_type: vk::IndexType,
    index_data: vk::DeviceAddress,
    index_stride: vk::DeviceSize,
    indexing_mode: i32,
    end_caps: i32,
}

impl RoundLimbs {
    /// Pieces between points `index[i]` and `index[i] + 1`, where a point is a position and a radius.
    pub fn new(points: u64, index: u64) -> Self {
        Self {
            ty: GEOMETRY,
            next: std::ptr::null(),
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            vertex_data: points,
            vertex_stride: 16,
            radius_format: vk::Format::R32_SFLOAT,
            radius_data: points + 12,
            radius_stride: 16,
            index_type: vk::IndexType::UINT32,
            index_data: index,
            index_stride: 4,
            indexing_mode: 1, // successive
            end_caps: 1,      // chained: caps only where a chain ends
        }
    }
    /// The returned geometry points to `self`.
    pub fn geometry(&self) -> vk::AccelerationStructureGeometryKHR<'_> {
        let mut geometry = vk::AccelerationStructureGeometryKHR::default().geometry_type(LINEAR_SWEPT_SPHERES).flags(vk::GeometryFlagsKHR::OPAQUE);
        geometry.p_next = std::ptr::from_ref(self).cast();
        geometry
    }
}

/// Does this card meet round limbs in hardware?
pub fn has_round_limbs(gpu: &Gpu) -> bool {
    gpu.round_limbs
}
