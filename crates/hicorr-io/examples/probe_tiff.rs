//! Temporary diagnostic: decode one image the way the app's viewport does.

fn main() {
    for path in std::env::args().skip(1) {
        let probe = hicorr_io::image::probe_size(&path);
        let full = hicorr_io::image::load_image_2d(&path).map(|i| (i.width(), i.height(), i.min_max()));
        let eight = hicorr_io::image::load_image_2d_8bit(&path).map(|i| (i.width(), i.height()));
        println!("{path}\n  probe: {probe:?}\n  full:  {full:?}\n  8bit:  {eight:?}");
    }
}
