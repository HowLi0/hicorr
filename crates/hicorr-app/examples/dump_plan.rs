fn main() {
    let v = serde_json::to_value(hicorr::Dic2DPlan::default()).unwrap();
    println!("{}", serde_json::to_string_pretty(&v).unwrap());
}
