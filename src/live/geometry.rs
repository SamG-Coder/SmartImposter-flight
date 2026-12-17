//! Real 3D trees for rays: limbs as chains of round tapered pieces, which the card meets in hardware, and every leaf
//! as a card of its own. The processor hands over a skeleton and nothing else. A compute shader lays out the leaves
//! just before the card builds its tree of boxes over them, and what it wrote is forgotten after that.

use super::close::MeshRecord;
use super::merge::TreeRecord;
use super::nv::RoundLimbs;
use crate::accel::triangles_geometry;
use crate::gpu::{Buffer, Gpu};
use anyhow::{Context, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};

type Cut<'a> = vk::AccelerationStructureTrianglesOpacityMicromapEXT<'a>;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Push {
    trees: u64,
    corners: u64,
    tree: u32,
    pad: u32,
}

/// Round pieces and triangles need structures of their own.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Part {
    Limbs,
    Leaves,
}

impl Part {
    /// Of round pieces, or of triangles.
    pub fn count(&self, tree: &TreeRecord) -> u32 {
        match self {
            Part::Limbs => tree.piece_count,
            Part::Leaves => tree.cards() * (tree.columns - 1) * 2,
        }
    }
    /// Of the corners that the build reads, and of the number of the mask of every triangle.
    pub fn bytes(&self, tree: &TreeRecord) -> u64 {
        match self {
            Part::Limbs => 0,
            Part::Leaves => tree.cards() as u64 * (tree.columns as u64 * 2 * 12 + (tree.columns as u64 - 1) * 2 * 4),
        }
    }
}

/// One part of a tree to build: `number` is the tree's place in the list of records. A tree from close by (`mesh`, with
/// its number of triangles) is built from its own triangles instead.
pub struct Job {
    pub mesh: Option<(MeshRecord, u32)>,
    pub number: u32,
    pub tree: TreeRecord,
    pub part: Part,
    pub corners: u64,
    pub scratch: u64,
    pub into: vk::AccelerationStructureKHR,
}

pub struct Builder {
    layout: vk::PipelineLayout,
    cards: vk::Pipeline,
    /// Corners of cards in triangles, the same for every tree: for 2 and for 3 columns.
    order: [Buffer; 2],
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    masks: vk::MicromapEXT,
}

/// A block has at most so many leaves.
pub const MOST_LEAVES: u32 = 1 << 20;

impl Builder {
    /// `masks`: where leaves end (masks.rs).
    pub fn new(gpu: &Gpu, masks: vk::MicromapEXT) -> Result<Self> {
        let d = &gpu.device;
        let order = [2u32, 3].map(|columns| {
            let mut list = Vec::with_capacity(MOST_LEAVES as usize * 6 * (columns as usize - 1));
            for leaf in 0..MOST_LEAVES {
                for c in 0..columns - 1 {
                    let a = leaf * columns * 2 + c;
                    list.extend([a, a + 1, a + columns + 1, a, a + columns + 1, a + columns]);
                }
            }
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
            gpu.upload_buffer(bytemuck::cast_slice(&list), usage, "order of leaf corners")
        });
        let [plain, folded] = order;
        unsafe {
            let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: std::mem::size_of::<Push>() as u32 }];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)?;
            let module = gpu.shader_module(include_bytes!(concat!(env!("OUT_DIR"), "/live_cards.comp.spv")))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let cards = d
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
                .map_err(|e| e.1)
                .context("the pipeline that lays out leaves")?[0];
            d.destroy_shader_module(module, None);
            Ok(Self { layout, cards, order: [plain?, folded?], flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE, masks })
        }
    }

    fn geometry<'a>(&self, tree: &TreeRecord, limbs: &'a RoundLimbs, leaves: &'a mut Cut<'_>, part: Part, corners: u64) -> vk::AccelerationStructureGeometryKHR<'a> {
        if part == Part::Limbs {
            return limbs.geometry();
        }
        let count = tree.cards() * tree.columns * 2;
        let mut geometry = triangles_geometry(corners, count, self.order[tree.columns as usize - 2].addr).flags(vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION);
        // Which mask each triangle has was written behind the corners.
        leaves.index_type = vk::IndexType::UINT32;
        leaves.index_buffer = vk::DeviceOrHostAddressConstKHR { device_address: corners + count as u64 * 12 };
        leaves.index_stride = 4;
        leaves.micromap = self.masks;
        geometry.geometry.triangles.p_next = std::ptr::from_ref(leaves).cast();
        geometry
    }

    /// The three geometries of a tree from close by: wood is solid; cards and modelled leaves are cut out by their picture.
    fn mesh_geometries(mesh: &MeshRecord, total: u32) -> [(vk::AccelerationStructureGeometryKHR<'static>, u32); 3] {
        let counts = mesh.counts(total);
        [0, 1, 2].map(|k| {
            let mut g = triangles_geometry(mesh.positions, mesh.vertices, mesh.triangles + mesh.first[k] as u64 * 12);
            if k > 0 {
                g = g.flags(vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION);
            }
            (g, counts[k])
        })
    }

    /// Bytes of the finished structure of a tree from close by, and of the memory that building it needs.
    pub fn mesh_sizes(&self, gpu: &Gpu, mesh: &MeshRecord, total: u32) -> (u64, u64) {
        let parts = Self::mesh_geometries(mesh, total);
        let geometries = parts.map(|p| p.0);
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(self.flags)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { gpu.accel_fn.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &parts.map(|p| p.1), &mut sizes) };
        (sizes.acceleration_structure_size, sizes.build_scratch_size)
    }

    /// Bytes of the finished structure, and of the memory that building it needs.
    pub fn sizes(&self, gpu: &Gpu, tree: &TreeRecord, part: Part) -> (u64, u64) {
        let limbs = RoundLimbs::new(tree.points, tree.pieces);
        let usage = [super::masks::usage(Part::Leaves.count(tree))];
        let mut cut = Cut::default().usage_counts(&usage);
        let geometry = [self.geometry(tree, &limbs, &mut cut, part, 0)];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(self.flags)
            .geometries(&geometry);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        let count = [part.count(tree)];
        unsafe { gpu.accel_fn.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &count, &mut sizes) };
        (sizes.acceleration_structure_size, sizes.build_scratch_size)
    }

    /// Lays out the leaves of all these trees. `trees` is the address of their records.
    pub fn record_cards(&self, gpu: &Gpu, cb: vk::CommandBuffer, trees: u64, jobs: &[Job]) {
        let d = &gpu.device;
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.cards);
            for job in jobs.iter().filter(|j| j.part == Part::Leaves && j.mesh.is_none()) {
                let push = Push { trees, corners: job.corners, tree: job.number, pad: 0 };
                d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                d.cmd_dispatch(cb, job.tree.cards().div_ceil(64), 1, 1);
            }
        }
        let build = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        gpu.memory_barrier(cb, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_WRITE, build, vk::AccessFlags2::SHADER_READ);
    }

    /// Builds what rays meet.
    pub fn record_builds(&self, gpu: &Gpu, cb: vk::CommandBuffer, jobs: &[Job]) {
        let limbs: Vec<_> = jobs.iter().map(|j| RoundLimbs::new(j.tree.points, j.tree.pieces)).collect();
        let usages: Vec<_> = jobs.iter().map(|j| [super::masks::usage(Part::Leaves.count(&j.tree))]).collect();
        let mut cuts: Vec<_> = usages.iter().map(|u| Cut::default().usage_counts(u)).collect();
        let mut geometries: Vec<Vec<vk::AccelerationStructureGeometryKHR>> = Vec::with_capacity(jobs.len());
        let mut ranges: Vec<Vec<vk::AccelerationStructureBuildRangeInfoKHR>> = Vec::with_capacity(jobs.len());
        for ((j, l), c) in jobs.iter().zip(&limbs).zip(&mut cuts) {
            let range = |count| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count);
            match &j.mesh {
                Some((mesh, total)) => {
                    let parts = Self::mesh_geometries(mesh, *total);
                    geometries.push(parts.iter().map(|p| p.0).collect());
                    ranges.push(parts.iter().map(|p| range(p.1)).collect());
                }
                None => {
                    geometries.push(vec![self.geometry(&j.tree, l, c, j.part, j.corners)]);
                    ranges.push(vec![range(j.part.count(&j.tree))]);
                }
            }
        }
        let infos: Vec<_> = jobs
            .iter()
            .zip(&geometries)
            .map(|(j, g)| {
                vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                    .flags(self.flags)
                    .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                    .dst_acceleration_structure(j.into)
                    .geometries(g)
                    .scratch_data(vk::DeviceOrHostAddressKHR { device_address: j.scratch })
            })
            .collect();
        let ranges: Vec<&[_]> = ranges.iter().map(|r| &r[..]).collect();
        unsafe { gpu.accel_fn.cmd_build_acceleration_structures(cb, &infos, &ranges) };
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        unsafe {
            gpu.device.destroy_pipeline(self.cards, None);
            gpu.device.destroy_pipeline_layout(self.layout, None);
        }
        for b in &mut self.order {
            gpu.destroy_buffer(b);
        }
    }
}
