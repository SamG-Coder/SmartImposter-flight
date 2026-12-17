//! The living forest: trees that TreeGen grows while the camera flies towards them. The processor only works out where
//! their limbs run. Bark and leaves are made by the graphics card, as real geometry close by, and as small pictures far
//! away.

pub mod bench;
pub mod check;
pub mod far;
pub mod close;
pub mod flight;
pub mod forest;
pub mod geometry;
pub mod land;
pub mod looks;
pub mod masks;
pub mod merge;
pub mod nv;
pub mod pictures;
pub mod pool;
pub mod treegen;

/// Hit records of the shader binding table (renderer.rs create_rt_pipeline_with).
pub const HIT_LIMB: u32 = 5;
pub const HIT_LEAF: u32 = 6;
/// Trees from close by: TreeGen's own meshes (close.rs)
pub const HIT_MESH: u32 = 7;
