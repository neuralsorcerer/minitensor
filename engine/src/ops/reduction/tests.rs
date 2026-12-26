// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! What each of the basic reductions gives, on inputs small enough to read.

use super::*;
use crate::{tensor::DataType, test_support::tensor_of};

#[test]
fn test_argmax_along_dim() {
    let t = tensor_of(vec![1.0f32, 5.0, 3.0, 4.0, 2.0, 6.0], vec![2, 3], false);
    let result = argmax(&t, Some(1), false).unwrap();
    let res = result.data().as_i64_slice().unwrap();
    assert_eq!(res, &[1, 2]);
}

#[test]
fn test_argmin_along_dim_keepdim() {
    let t = tensor_of(vec![1.0f32, 5.0, 3.0, 4.0, 2.0, 6.0], vec![2, 3], false);
    let result = argmin(&t, Some(1), true).unwrap();
    assert_eq!(result.shape().dims(), &[2, 1]);
    let res = result.data().as_i64_slice().unwrap();
    assert_eq!(res, &[0, 1]);
}

#[test]
fn test_all_any_global() {
    let t = tensor_of(vec![1i32, 0, 2, 3], vec![2, 2], false);
    let all_res = all(&t, None, false).unwrap();
    let any_res = any(&t, None, false).unwrap();
    assert!(!all_res.data().as_bool_slice().unwrap()[0]);
    assert!(any_res.data().as_bool_slice().unwrap()[0]);
}

#[test]
fn test_all_along_dim() {
    let t = tensor_of(vec![true, false, true, true], vec![2, 2], false);
    let res = all(&t, Some(vec![1]), false).unwrap();
    assert_eq!(res.data().as_bool_slice().unwrap(), &[false, true]);
}

#[test]
fn test_sum_global_and_keepdim() {
    let t = tensor_of(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], false);
    let s = sum(&t, None, false).unwrap();
    assert_eq!(s.shape().dims(), &[] as &[usize]);
    assert_eq!(s.data().as_f32_slice().unwrap()[0], 10.0);
    let s_keep = sum(&t, None, true).unwrap();
    assert_eq!(s_keep.shape().dims(), &[1, 1]);
    assert_eq!(s_keep.data().as_f32_slice().unwrap()[0], 10.0);
}

#[test]
fn test_sum_along_dim() {
    let t = tensor_of(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], false);
    let res = sum(&t, Some(vec![0]), false).unwrap();
    assert_eq!(res.shape().dims(), &[2]);
    assert_eq!(res.data().as_f32_slice().unwrap(), &[4.0, 6.0]);
}

#[test]
fn test_sum_bool_counts_into_int64() {
    // Summing a mask counts its true entries, in `int64`. `bool` itself
    // has nothing to accumulate in.
    let t = tensor_of(vec![true, false, true, true], vec![2, 2], false);

    let per_column = sum(&t, Some(vec![0]), false).unwrap();
    assert_eq!(per_column.dtype(), DataType::Int64);
    assert_eq!(per_column.data().as_i64_slice().unwrap(), &[2, 1]);

    let total = sum(&t, None, false).unwrap();
    assert_eq!(total.dtype(), DataType::Int64);
    assert_eq!(total.data().as_i64_slice().unwrap(), &[3]);
}

#[test]
fn test_sum_multi_dim() {
    let t = tensor_of(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], false);
    let res = sum(&t, Some(vec![0, 1]), false).unwrap();
    assert!(res.shape().is_scalar());
    assert_eq!(res.data().as_f32_slice().unwrap()[0], 10.0);
    let res_keep = sum(&t, Some(vec![0, 1]), true).unwrap();
    assert_eq!(res_keep.shape().dims(), &[1, 1]);
    assert_eq!(res_keep.data().as_f32_slice().unwrap()[0], 10.0);
}

#[test]
fn test_prod_global_and_keepdim() {
    let t = tensor_of(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], false);
    let p = prod(&t, None, false).unwrap();
    assert_eq!(p.data().as_f32_slice().unwrap()[0], 24.0);
    let p_keep = prod(&t, None, true).unwrap();
    assert_eq!(p_keep.shape().dims(), &[1, 1]);
    assert_eq!(p_keep.data().as_f32_slice().unwrap()[0], 24.0);
}

#[test]
fn test_prod_along_dim() {
    let t = tensor_of(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], false);
    let res = prod(&t, Some(vec![0]), false).unwrap();
    assert_eq!(res.data().as_f32_slice().unwrap(), &[3.0, 8.0]);
}

#[test]
fn test_mean_along_dim() {
    let t = tensor_of(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], false);
    let res = mean(&t, Some(vec![1]), true).unwrap();
    assert_eq!(res.shape().dims(), &[2, 1]);
    assert_eq!(res.data().as_f32_slice().unwrap(), &[1.5, 3.5]);
}

#[test]
fn test_mean_int_support() {
    let t = tensor_of(vec![1i32, 2, 3, 4], vec![2, 2], false);
    let res = mean(&t, Some(vec![0isize]), false).unwrap();
    assert_eq!(res.dtype(), DataType::Float32);
    assert_eq!(res.data().as_f32_slice().unwrap(), &[2.0, 3.0]);
}
