//! The living forest: trees that TreeGen grows while the camera flies towards them. The processor only works out where
//! their limbs run. Bark and leaves are made by the graphics card, which bakes them into small pictures, one towards
//! the camera and one towards the sun, for the impostors that rays meet.

pub mod bake;
pub mod bench;
pub mod check;
pub mod treegen;
