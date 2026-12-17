//! The flight over the living forest: a long way round through the hills, close above the trees.

use super::land::height;
use glam::{Vec2, Vec3};

/// Radius of the way round (m), about.
const WIDE: f32 = 5200.0;

pub struct Flight {
    /// Metres per second.
    pub speed: f32,
    /// Where on the way round, as an angle.
    turn: f32,
    pub flown: f32,
    height: f32,
    yaw: f32,
    pitch: f32,
}

fn way(turn: f32) -> Vec2 {
    let r = WIDE + 800.0 * (5.0 * turn).sin() + 260.0 * (13.0 * turn + 1.0).sin();
    Vec2::new(turn.cos(), turn.sin()) * r
}

impl Flight {
    pub fn new(speed: f32, start: f32) -> Self {
        let mut f = Self { speed, turn: start, flown: 0.0, height: 0.0, yaw: 0.0, pitch: 0.0 };
        f.height = f.wish().0;
        (f.yaw, f.pitch) = f.look();
        f
    }

    /// Metres of the way for one unit of `turn` here.
    fn stretch(&self) -> f32 {
        (way(self.turn + 1e-3) - way(self.turn - 1e-3)).length() / 2e-3
    }

    /// The height to fly at, above what lies ahead.
    fn wish(&self) -> (f32, f32) {
        let stretch = self.stretch();
        let mut sum = 0.0;
        let mut top = f32::MIN;
        for i in 0..16 {
            let p = way(self.turn + (i as f32 * 30.0 - 60.0) / stretch);
            let h = height(p.x, p.y);
            sum += h / 16.0;
            top = top.max(h);
        }
        let over = 46.0 + 13.0 * (self.turn * 37.0).sin();
        ((sum * 0.45 + top * 0.55) + over, over)
    }

    fn look(&self) -> (f32, f32) {
        let ahead = way(self.turn + 220.0 / self.stretch()) - way(self.turn);
        (ahead.x.atan2(-ahead.y), (-0.19f32 - (self.turn * 23.0).sin() * 0.05))
    }

    /// Flies on for `dt` seconds. Returns the place of the camera, where it looks, and up or down.
    pub fn step(&mut self, dt: f32) -> (Vec3, f32, f32) {
        self.turn += self.speed * dt / self.stretch();
        self.flown += self.speed * dt;
        let ease = |rate: f32| 1.0 - (-rate * dt).exp();
        self.height += (self.wish().0 - self.height) * ease(1.6);
        let (yaw, pitch) = self.look();
        let round = std::f32::consts::TAU;
        self.yaw += ((yaw - self.yaw + 0.5 * round).rem_euclid(round) - 0.5 * round) * ease(1.5);
        self.pitch += (pitch - self.pitch) * ease(1.2);
        let p = way(self.turn);
        (Vec3::new(p.x, self.height, p.y), self.yaw, self.pitch)
    }
}
