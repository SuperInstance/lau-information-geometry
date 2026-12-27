use lau_information_geometry::*;
fn main() {
    let fi = FisherInformation::new();
    let p = NormalDistribution::new(0.0, 1.0);
    let q = NormalDistribution::new(2.0, 3.0);
    let dist = fi.fisher_rao_distance(&p, &q);
    let kl = fi.kl_divergence_normal(&p, &q);
    assert!(kl >= 0.0);
    let checksum = ((dist * 1e9).round() as i64) + ((kl * 1e9).round() as i64);
    println!(
        "PROVING lau-information-geometry fisher_rao={:.9} kl={:.9} checksum={}",
        dist, kl, checksum
    );
}
