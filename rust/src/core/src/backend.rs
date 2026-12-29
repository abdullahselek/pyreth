pub fn get_runtime_version() -> String {
    let info = ort::info();
    println!("ONNX Runtime info: {}", info);
    let splitted_info = info.split(",");
    let mut iter = splitted_info.take(1);
    let item = iter.next();
    let str_item = item.unwrap();
    let release_version = str_item.split("=").last().unwrap();
    release_version.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_runtime_version() {
        assert_eq!(get_runtime_version(), "rel-1.31.0")
    }
}
