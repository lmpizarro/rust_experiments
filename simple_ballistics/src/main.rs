use std::{f64::consts::PI, fmt};

const ACCEL_G: f64 = -9.81;

pub struct Ballistics {
    dt: f64, // time step
    y0: f64, // altitude
    time: f64,
    v0: f64,
    angle: f64,
}

impl Ballistics {
    pub fn new(dt: f64, v0: f64, angle: f64) -> Self {
        Self {
            dt,
            y0: 0.0,
            time: 0.0,
            v0: v0,
            angle: angle,
        }
    }

    pub fn drop(&mut self, step: u32) -> f64 {
        self.time = step as f64 * self.dt;

        self.y0 + self.v0 * self.angle.sin() * self.time + (self.time * self.time) * ACCEL_G / 2.0
    }

    pub fn range(&mut self, step: u32) -> f64 {
        self.angle.cos() * self.v0 * self.dt * step as f64
    }

    pub fn get_time(&mut self) -> f64 {
        self.time
    }
}

impl fmt::Display for Ballistics {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "(dt {}, v0 {}, angle {})", self.dt, self.v0, self.angle)
    }
}

pub struct BallisticsResults {
    step: u32,
    time: f64,
    drop: f64,
    range: f64,
}

impl BallisticsResults {
    pub fn new(step: u32, ballistics: &mut Ballistics) -> Self {
        Self {
            step: step,
            time: ballistics.get_time(),
            drop: ballistics.drop(step),
            range: ballistics.range(step),
        }
    }
}
impl fmt::Display for BallisticsResults {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{}, {:.4}, {:.4}, {:.4}",
            self.step, self.time, self.drop, self.range
        )
    }
}

impl Clone for BallisticsResults {
    fn clone(&self) -> Self {
        Self {
            step: self.step,
            time: self.time,
            drop: self.drop,
            range: self.range,
        }
    }
}

#[derive(Debug)]
pub struct Point {
    x: f64,
    y: f64,
}

fn simulate_trajectory(v0: f64, angle_deg: f64, mass_kg: f64, area_m2: f64, cd: f64) -> Vec<Point> {
    let g = 9.81;
    let rho = 1.225; // Air density at sea level (kg/m^3)
    let dt = 0.001; // Time step (1 millisecond)

    let rad = angle_deg.to_radians();
    let mut vx = v0 * rad.cos();
    let mut vy = v0 * rad.sin();
    let mut x = 0.0;
    let mut y = 0.0;

    let mut path = Vec::new();
    let k = (0.5 * rho * cd * area_m2) / mass_kg; // Combined drag constant

    while y >= 0.0 {
        path.push(Point { x, y });

        let v = (vx * vx + vy * vy).sqrt(); // Total speed
        let ax = -k * v * vx;
        let ay = -g - (k * v * vy);

        // Update velocities and positions
        vx += ax * dt;
        vy += ay * dt;
        x += vx * dt;
        y += vy * dt;
    }

    path
}

fn simulate() {
    let angle_deg: f64 = 0.325;
    let radians: f64 = angle_deg.to_radians();

    let mut ballistic = Ballistics::new(0.001, 360.0, radians); // 304 for 1000 feet/seconds

    let mut step = 0;
    const STEPS: usize = 150;

    let mut array_results: [Option<BallisticsResults>; STEPS] = [const { None }; STEPS];

    for step in 0..STEPS {
        let result = BallisticsResults::new(step as u32, &mut ballistic);
        array_results[step] = Some(result);
    }
    println!("step, time,range, drop ");

    for result in array_results.iter().flatten() {
        println!("{}", result);
    }

    let mut vec_results: Vec<BallisticsResults> = Vec::new();
    while step < 10_000 {
        let result = BallisticsResults::new(step, &mut ballistic);
        vec_results.push(result.clone());
        if result.drop < 0.0 {
            break;
        }
        step += 1;
    }
    println!("step, time,range, drop ");

    for result in vec_results.iter() {
        println!("{}", result);
    }

    println!("{}", ballistic);
}



fn main() {
    simulate();
    let angle_deg: f64 = 0.325;
    let  v0= 360.0 ;
    let  mass_kg = 0.0025919564 ;
    let diameter:f64 = 0.005588;
    let area_m2:f64 = PI*diameter*diameter/4.0;
    let cd = 0.24; // typical for a .22 lr bullet
    let output = simulate_trajectory(v0, angle_deg, mass_kg, area_m2, cd);
    for e in output{
        println!("{:?}", e)
    }
}
/*
https://www.mcarbo.com/22LR-Ballistics-Chart

*/
