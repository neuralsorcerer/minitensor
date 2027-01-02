// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

#![allow(clippy::module_inception)]

mod tests {
    use crate::autograd::*;
    use crate::device::Device;
    use crate::error::{MinitensorError, Result};
    use crate::ops::{activation, arithmetic, reduction};
    use crate::tensor::DataType;
    use crate::tensor::{Shape, Tensor, TensorData};
    use crate::test_support::tensor_of;
    use rustc_hash::FxHashMap;
    use std::sync::Arc;

    /// How many gradients the global graph currently stores.
    fn backward_collect_len() -> usize {
        crate::autograd::ops::core::graph_gradient_count()
    }

    /// `copy_` of a source that requires a gradient into a tensor computed from
    /// others is recorded as the source: the source gets the gradient, and the
    /// tensor's old inputs get none. Written unrecorded, the copy cut the
    /// source out of the graph.
    #[test]
    fn a_recorded_copy_sends_the_gradient_to_its_source() {
        clear_graph().unwrap();
        let tracked = |values: Vec<f64>| {
            Tensor::new(
                Arc::new(TensorData::from_vec(
                    values,
                    DataType::Float64,
                    Device::cpu(),
                )),
                Shape::new(vec![3]),
                DataType::Float64,
                Device::cpu(),
                true,
            )
        };
        let x = tracked(vec![1.0, 2.0, 3.0]);
        let source = tracked(vec![4.0, 5.0, 6.0]);
        let mut y = arithmetic::mul(&x, &x).unwrap();
        y.copy_(&source).unwrap();

        let loss = reduction::sum(&arithmetic::mul(&y, &y).unwrap(), None, false).unwrap();
        backward(&loss, None).unwrap();
        let grad = get_gradient(&source).unwrap();
        assert_eq!(grad.data().as_f64_slice().unwrap(), &[8.0, 10.0, 12.0]);
        assert!(get_gradient(&x).is_none());
        clear_graph().unwrap();
    }

    /// Repeated forward/backward without an optimizer step used to grow the
    /// stored gradient map forever. Interior tensors get a fresh id on every
    /// forward pass, so an entry was added per interior tensor per backward and
    /// nothing but `optimizer.step()` resetting the whole graph ever removed
    /// one. That is exactly the shape of gradient accumulation: `backward()` a
    /// few times, `step()` once.
    #[test]
    fn repeated_backward_without_a_step_keeps_the_gradient_map_bounded() {
        use crate::ops::linalg::matmul;

        clear_graph().unwrap();
        let w = Tensor::ones(
            Shape::new(vec![8, 8]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let x = Tensor::ones(
            Shape::new(vec![4, 8]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let mut sizes = Vec::new();
        for _ in 0..8 {
            let h = activation::relu(&matmul(&x, &w).unwrap()).unwrap();
            let loss = reduction::sum(&h, None, false).unwrap();
            backward(&loss, None).unwrap();
            // What the bindings do for a non-retaining backward.
            mark_graph_consumed();
            release_saved_subgraph(&loss);
            sizes.push(backward_collect_len());
        }

        // Steady state from the second pass on. Without the bound this grew by
        // one entry per interior tensor on every pass.
        let steady = sizes[1];
        for (pass, &n) in sizes.iter().enumerate().skip(1) {
            assert_eq!(
                n, steady,
                "pass {pass} stored {n} gradients, pass 1 stored {steady}"
            );
        }
        clear_graph().unwrap();
    }

    /// Bounding the map must not cost the accumulation itself: the leaf
    /// gradients are the whole point of running several backwards before a
    /// step, and they have to keep adding up.
    #[test]
    fn leaf_gradients_accumulate_across_released_passes() {
        use crate::ops::linalg::matmul;

        clear_graph().unwrap();
        let w = Tensor::ones(
            Shape::new(vec![8, 8]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let x = Tensor::ones(
            Shape::new(vec![4, 8]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let mut previous: Option<f32> = None;
        for pass in 1..=4u32 {
            let loss = reduction::sum(&matmul(&x, &w).unwrap(), None, false).unwrap();
            backward(&loss, None).unwrap();
            mark_graph_consumed();
            release_saved_subgraph(&loss);

            let grad = get_gradient(&w).expect("leaf gradient survives release");
            let first = grad.data().as_f32_slice().unwrap()[0];
            if let Some(prev) = previous {
                assert!(
                    first > prev,
                    "pass {pass} did not add to the stored gradient ({first} vs {prev})"
                );
            }
            // Each pass contributes the same amount, so after `pass` passes the
            // stored gradient is `pass` times one pass's worth.
            assert_eq!(first, 4.0 * pass as f32);
            previous = Some(first);
        }
        clear_graph().unwrap();
    }

    #[test]
    fn test_tensor_id_generation() {
        let id1 = TensorId::new(DataType::Float32);
        let id2 = TensorId::new(DataType::Float32);
        assert_ne!(id1, id2);
    }

    #[test]
    fn test_computation_graph() {
        let mut graph = ComputationGraph::new();
        let tensor_id = TensorId::new(DataType::Float32);

        let grad_fn = Arc::new(AddBackward {
            input_shapes: [vec![2, 2], vec![2, 2]],
            input_ids: [
                TensorId::new(DataType::Float32),
                TensorId::new(DataType::Float32),
            ],
            input_requires_grad: [true, true],
        });

        graph.add_tensor_with_grad_req(tensor_id, Some(grad_fn), true);
        assert!(graph.nodes().contains_key(&tensor_id));
    }

    #[test]
    fn test_add_backward() {
        let grad_fn = AddBackward {
            input_shapes: [vec![2, 2], vec![2, 2]],
            input_ids: [
                TensorId::new(DataType::Float32),
                TensorId::new(DataType::Float32),
            ],
            input_requires_grad: [true, true],
        };

        let grad_output = Tensor::ones(
            Shape::new(vec![2, 2]),
            crate::tensor::DataType::Float32,
            Device::cpu(),
            false,
        );
        let gradients = grad_fn.backward(&grad_output).unwrap();

        assert_eq!(gradients.len(), 2);
    }

    #[test]
    fn test_add_backward_same_input_accumulates() {
        // `x + x`: both operands are the same tensor. The two gradient
        // contributions must be summed (2), not overwritten (1).
        let shared = TensorId::new(DataType::Float32);
        let grad_fn = AddBackward {
            input_shapes: [vec![3], vec![3]],
            input_ids: [shared, shared],
            input_requires_grad: [true, true],
        };

        let grad_output =
            Tensor::ones(Shape::new(vec![3]), DataType::Float32, Device::cpu(), false);
        let gradients = grad_fn.backward(&grad_output).unwrap();

        assert_eq!(gradients.len(), 1);
        let grad = gradients.get(&shared).unwrap();
        for &v in grad.data().as_f32_slice().unwrap() {
            assert_eq!(v, 2.0);
        }
    }

    #[test]
    fn test_mul_backward_same_input_accumulates() {
        // `x * x`: d/dx(x^2) = 2x. With shared operands the backward emits the
        // same id twice (grad*rhs and grad*lhs); both must accumulate.
        let shared = TensorId::new(DataType::Float32);
        let x = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, 2.0, 3.0], Device::cpu())),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let grad_fn = MulBackward {
            lhs: x.clone(),
            rhs: x.clone(),
            input_ids: [shared, shared],
            input_requires_grad: [true, true],
        };

        let grad_output =
            Tensor::ones(Shape::new(vec![3]), DataType::Float32, Device::cpu(), false);
        let gradients = grad_fn.backward(&grad_output).unwrap();

        assert_eq!(gradients.len(), 1);
        let grad = gradients.get(&shared).unwrap();
        let expected = [2.0f32, 4.0, 6.0];
        for (&got, &want) in grad
            .data()
            .as_f32_slice()
            .unwrap()
            .iter()
            .zip(expected.iter())
        {
            assert_eq!(got, want);
        }
    }

    #[test]
    fn test_reduce_gradient_for_broadcasting() {
        let grad_output = Tensor::ones(
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let target_shape = Shape::new(vec![2, 1]);
        let reduced = reduce_gradient_for_broadcasting(&grad_output, &target_shape).unwrap();
        assert_eq!(reduced.shape().dims(), &[2, 1]);
        let slice = reduced.data().as_f32_slice().unwrap();
        assert!(slice.iter().all(|&x| (x - 3.0).abs() < 1e-6));
    }

    #[test]
    fn test_reduce_gradient_multiple_axes() {
        let grad_output = Tensor::ones(
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let target_shape = Shape::new(vec![1, 1]);
        let reduced = reduce_gradient_for_broadcasting(&grad_output, &target_shape).unwrap();
        assert_eq!(reduced.shape().dims(), &[1, 1]);
        let slice = reduced.data().as_f32_slice().unwrap();
        assert!((slice[0] - 6.0).abs() < 1e-6);
    }

    #[test]
    fn test_reduce_gradient_with_leading_and_inner_axes() {
        let grad_output = Tensor::ones(
            Shape::new(vec![4, 2, 3, 5]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let target_shape = Shape::new(vec![2, 1, 5]);
        let reduced = reduce_gradient_for_broadcasting(&grad_output, &target_shape).unwrap();
        assert_eq!(reduced.shape().dims(), &[2, 1, 5]);
        let slice = reduced.data().as_f32_slice().unwrap();
        assert!(slice.iter().all(|&x| (x - 12.0).abs() < 1e-6));
    }

    #[test]
    fn test_reduce_gradient_noop_for_same_shape() {
        let grad_output = Tensor::ones(
            Shape::new(vec![2, 3, 4]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let target_shape = grad_output.shape().clone();
        let reduced = reduce_gradient_for_broadcasting(&grad_output, &target_shape).unwrap();
        assert_eq!(reduced.shape().dims(), &[2, 3, 4]);
        assert!(reduced.allclose(&grad_output, 1e-6, 1e-6));
    }

    #[test]
    fn test_reduce_gradient_invalid_broadcast() {
        let grad_output = Tensor::ones(
            Shape::new(vec![2, 1]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let target_shape = Shape::new(vec![2, 2]);
        let err = reduce_gradient_for_broadcasting(&grad_output, &target_shape)
            .expect_err("expected invalid broadcast error");
        assert!(matches!(err, MinitensorError::BroadcastError { .. }));
    }

    #[test]
    fn test_reduce_gradient_zero_dim_broadcast() {
        let grad_output = Tensor::ones(
            Shape::new(vec![0, 2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let target_shape = Shape::new(vec![1, 2]);
        let reduced = reduce_gradient_for_broadcasting(&grad_output, &target_shape).unwrap();
        assert_eq!(reduced.shape().dims(), &[1, 2]);
        let slice = reduced.data().as_f32_slice().unwrap();
        assert!(slice.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_softmax_backward_dim1() {
        let input = Tensor::new(
            Arc::new(TensorData::from_vec_f32(
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                Device::cpu(),
            )),
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let softmax_out = activation::softmax(&input, Some(1)).unwrap();
        let grad_output = Tensor::new(
            Arc::new(TensorData::from_vec_f32(
                vec![0.5, -1.0, 2.0, 0.25, 3.0, -0.75],
                Device::cpu(),
            )),
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let grad_y = arithmetic::mul(&grad_output, &softmax_out).unwrap();
        let sum = reduction::sum(&grad_y, Some(vec![1]), true).unwrap();
        let sub = arithmetic::sub(&grad_output, &sum).unwrap();
        let expected = arithmetic::mul(&softmax_out, &sub).unwrap();

        let leaf = input.requires_grad_(true);
        let output = activation::softmax(&leaf, Some(1)).unwrap();
        let grads = output.grad_fn().unwrap().backward(&grad_output).unwrap();
        assert!(grads[&leaf.id()].allclose(&expected, 1e-6, 1e-6));
    }

    #[test]
    fn test_softmax_backward_dim0_f64() {
        let data: Vec<f64> = (1..=6).map(|v| v as f64).collect();
        let input = Tensor::new(
            Arc::new(TensorData::from_vec_f64(data, Device::cpu())),
            Shape::new(vec![2, 3]),
            DataType::Float64,
            Device::cpu(),
            false,
        );
        let softmax_out = activation::softmax(&input, Some(0)).unwrap();
        let grad_output = Tensor::new(
            Arc::new(TensorData::from_vec_f64(
                vec![0.5, -1.0, 2.0, 0.25, 3.0, -0.75],
                Device::cpu(),
            )),
            Shape::new(vec![2, 3]),
            DataType::Float64,
            Device::cpu(),
            false,
        );
        let grad_y = arithmetic::mul(&grad_output, &softmax_out).unwrap();
        let sum = reduction::sum(&grad_y, Some(vec![0]), true).unwrap();
        let sub = arithmetic::sub(&grad_output, &sum).unwrap();
        let expected = arithmetic::mul(&softmax_out, &sub).unwrap();

        let leaf = input.requires_grad_(true);
        let output = activation::softmax(&leaf, Some(0)).unwrap();
        let grads = output.grad_fn().unwrap().backward(&grad_output).unwrap();
        assert!(grads[&leaf.id()].allclose(&expected, 1e-6, 1e-6));
    }

    #[test]
    fn test_backward_broadcast_addition() {
        clear_graph().unwrap();

        let a = Tensor::ones(
            Shape::new(vec![2, 3]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let b = Tensor::ones(Shape::new(vec![3]), DataType::Float32, Device::cpu(), true);
        let out = arithmetic::add(&a, &b).unwrap();

        let grad = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
        let grads = backward_collect(&out, Some(grad)).unwrap();

        let grad_a = grads.get(&a.id()).unwrap();
        let grad_b = grads.get(&b.id()).unwrap();
        assert_eq!(grad_a.shape().dims(), &[2, 3]);
        assert_eq!(grad_b.shape().dims(), &[3]);
        let slice_b = grad_b.data().as_f32_slice().unwrap();
        assert!(slice_b.iter().all(|&x| (x - 2.0).abs() < 1e-6));
    }

    /// A node written elsewhere that hands on the gradient it is given, whatever
    /// the dtype of its input.
    struct Passing([TensorId; 1]);

    impl GradientFunction for Passing {
        fn backward(&self, grad_output: &Tensor) -> Result<FxHashMap<TensorId, Tensor>> {
            Ok(FxHashMap::from_iter([(self.0[0], grad_output.clone())]))
        }

        fn input_ids(&self) -> &[TensorId] {
            &self.0
        }
    }

    /// Cast for it, the gradient would be rounded a second time: once here, and
    /// once where the node made it.
    #[test]
    fn a_node_that_answers_in_another_dtype_is_named() {
        clear_graph().unwrap();
        let narrow = tensor_of(vec![1.0f32, 2.0], vec![2], true);
        let wide = tensor_of(vec![1.0f64, 2.0], vec![2], true);
        let output = with_grad_fn(wide, Arc::new(Passing([narrow.id()]))).unwrap();
        let ones = Tensor::ones(Shape::new(vec![2]), DataType::Float64, Device::cpu(), false);
        let error = backward(&output, Some(ones)).unwrap_err().to_string();
        for part in ["Passing", "float64 gradient", "float32 input"] {
            assert!(
                error.to_lowercase().contains(&part.to_lowercase()),
                "{error}"
            );
        }
        assert!(get_gradient(&narrow).is_none());
        clear_graph().unwrap();
    }

    #[test]
    fn a_pass_begins_with_a_gradient_of_the_tensors_own_shape_and_dtype() {
        clear_graph().unwrap();
        let x = tensor_of(vec![1.0f32, 2.0], vec![2], true);
        let y = arithmetic::mul(&x, &x).unwrap();
        for wrong in [
            tensor_of(vec![1.0f64, 1.0], vec![2], false),
            tensor_of(vec![1.0f32], vec![1], false),
            tensor_of(vec![1.0f32, 1.0], vec![2, 1], false),
        ] {
            let error = backward(&y, Some(wrong)).unwrap_err().to_string();
            assert!(error.contains("backward() was given"), "{error}");
        }
        backward(&y, Some(tensor_of(vec![1.0f32, 1.0], vec![2], false))).unwrap();
        let grad = get_gradient(&x).unwrap();
        assert_eq!(grad.data().as_f32_slice().unwrap(), &[2.0, 4.0]);
        clear_graph().unwrap();
    }

    /// What the node of `output` makes of an incoming gradient of ones, for each
    /// of its operands.
    fn gradients_of_ones(output: &Tensor) -> FxHashMap<TensorId, Tensor> {
        let (shape, dtype) = (output.shape().clone(), output.dtype());
        let ones = Tensor::ones(shape, dtype, output.device(), false);
        output.grad_fn().unwrap().backward(&ones).unwrap()
    }

    #[test]
    fn test_matmul_backward_gradients() {
        let lhs = tensor_of(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], true);
        let rhs = tensor_of(vec![5.0f32, 6.0, 7.0, 8.0], vec![2, 2], true);
        let output = crate::ops::linalg::matmul(&lhs, &rhs).unwrap();
        let gradients = gradients_of_ones(&output);
        let of = |tensor: &Tensor| gradients[&tensor.id()].data().as_f32_slice().unwrap();
        assert_eq!(of(&lhs), &[11.0, 15.0, 11.0, 15.0]);
        assert_eq!(of(&rhs), &[4.0, 4.0, 6.0, 6.0]);
    }

    #[test]
    fn test_matmul_backward_batched() {
        let counting = |count: usize| (0..count).map(|x| x as f32).collect::<Vec<_>>();
        let lhs = tensor_of(counting(12), vec![2, 2, 3], true);
        let rhs = tensor_of(counting(24), vec![2, 3, 4], true);
        let output = crate::ops::linalg::matmul(&lhs, &rhs).unwrap();
        let gradients = gradients_of_ones(&output);
        // Each element the sum of the row, or of the column, it is multiplied by.
        for (place, got) in (gradients[&lhs.id()].data().as_f32_slice().unwrap())
            .iter()
            .enumerate()
        {
            let first = (place / 6 * 12 + place % 3 * 4) as f32;
            assert_eq!(*got, 4.0 * first + 6.0, "{place}");
        }
        for (place, got) in (gradients[&rhs.id()].data().as_f32_slice().unwrap())
            .iter()
            .enumerate()
        {
            let first = (place / 12 * 6 + place % 12 / 4) as f32;
            assert_eq!(*got, 2.0 * first + 3.0, "{place}");
        }
    }

    #[test]
    fn test_matmul_backward_requires_grad_flags() {
        let lhs = tensor_of(vec![1.0f32, 2.0, 3.0, 4.0], vec![2, 2], true);
        let rhs = tensor_of(vec![5.0f32, 6.0, 7.0, 8.0], vec![2, 2], false);
        let output = crate::ops::linalg::matmul(&lhs, &rhs).unwrap();
        let gradients = gradients_of_ones(&output);
        assert!(gradients.contains_key(&lhs.id()));
        assert!(!gradients.contains_key(&rhs.id()));
    }

    #[test]
    fn test_transpose_backward_permutation() {
        let _input = Tensor::new(
            Arc::new(TensorData::from_vec_f32(
                (0..24).map(|x| x as f32).collect(),
                Device::cpu(),
            )),
            Shape::new(vec![2, 3, 4]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let dims = vec![1, 2, 0];
        let grad_fn = TransposeBackward {
            dims: dims.clone(),
            input_id: TensorId::new(DataType::Float32),
        };
        let grad_output = Tensor::ones(
            Shape::new(vec![3, 4, 2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let grads = grad_fn.backward(&grad_output).unwrap();
        let grad_input = grads.values().next().unwrap();
        let mut inverse = vec![0; dims.len()];
        for (i, &d) in dims.iter().enumerate() {
            inverse[d] = i;
        }
        let mut expected = grad_output.clone();
        let mut current: Vec<usize> = (0..inverse.len()).collect();
        for i in 0..inverse.len() {
            let j = current.iter().position(|&x| x == inverse[i]).unwrap();
            if i != j {
                expected =
                    crate::ops::linalg::transpose(&expected, i as isize, j as isize).unwrap();
                current.swap(i, j);
            }
        }
        assert!(grad_input.allclose(&expected, 1e-6, 1e-6));
    }

    #[test]
    fn test_no_grad_guard_disables_recording() {
        clear_graph().unwrap();

        let a = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let b = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            true,
        );

        {
            let _guard = NoGradGuard::new();
            assert!(!is_grad_enabled());

            // New tensors created inside the scope never require gradients.
            let c = Tensor::ones(Shape::new(vec![2]), DataType::Float32, Device::cpu(), true);
            assert!(!c.requires_grad());

            // Operation results are detached leaves.
            let out = arithmetic::add(&a, &b).unwrap();
            assert!(!out.requires_grad());
            assert!(out.grad_fn().is_none());

            // Explicit opt-in still works.
            let opted = c.requires_grad_(true);
            assert!(opted.requires_grad());
        }

        // Mode restored: recording works again.
        assert!(is_grad_enabled());
        let out = arithmetic::add(&a, &b).unwrap();
        assert!(out.requires_grad());
        assert!(out.grad_fn().is_some());

        clear_graph().unwrap();
    }

    #[test]
    fn test_set_grad_enabled_round_trip() {
        assert!(is_grad_enabled());
        let prev = set_grad_enabled(false);
        assert!(prev);
        assert!(!is_grad_enabled());
        let prev = set_grad_enabled(true);
        assert!(!prev);
        assert!(is_grad_enabled());
    }

    #[test]
    fn test_frozen_inputs_receive_no_gradient() {
        clear_graph().unwrap();

        let trainable = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let frozen = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        type BinOp = fn(&Tensor, &Tensor) -> Result<Tensor>;
        let ops: [BinOp; 4] = [
            arithmetic::add,
            arithmetic::sub,
            arithmetic::mul,
            arithmetic::div,
        ];
        for op in ops {
            let out = op(&trainable, &frozen).unwrap();
            let grad = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
            let grads = backward_collect(&out, Some(grad)).unwrap();
            assert!(
                grads.contains_key(&trainable.id()),
                "trainable input must receive a gradient"
            );
            assert!(
                !grads.contains_key(&frozen.id()),
                "frozen input must not receive a gradient"
            );
            clear_graph().unwrap();
        }
    }

    #[test]
    fn test_loss_targets_receive_no_gradient() {
        clear_graph().unwrap();

        let predictions = Tensor::ones(
            Shape::new(vec![4, 3]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let targets = Tensor::ones(
            Shape::new(vec![4, 3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let loss = crate::ops::loss::mse_loss(&predictions, &targets, "mean").unwrap();
        let grads = backward_collect(&loss, None).unwrap();
        assert!(
            grads.contains_key(&predictions.id()),
            "predictions must receive a gradient"
        );
        assert!(
            !grads.contains_key(&targets.id()),
            "frozen targets must not receive a gradient"
        );
        clear_graph().unwrap();

        // When targets DO require grad, both gradients flow.
        let targets_rg = Tensor::ones(
            Shape::new(vec![4, 3]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let loss = crate::ops::loss::mse_loss(&predictions, &targets_rg, "mean").unwrap();
        let grads = backward_collect(&loss, None).unwrap();
        assert!(grads.contains_key(&predictions.id()));
        assert!(grads.contains_key(&targets_rg.id()));
        clear_graph().unwrap();
    }

    #[test]
    fn test_grad_accumulates_across_backward_passes() {
        // Successive backward() passes add into the stored gradient until the
        // graph/gradients are cleared.
        clear_graph().unwrap();
        let x = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, 2.0, 3.0], Device::cpu())),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let ones = || Tensor::ones(Shape::new(vec![3]), DataType::Float32, Device::cpu(), false);
        let two = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![2.0; 3], Device::cpu())),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );
        let three = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![3.0; 3], Device::cpu())),
            Shape::new(vec![3]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        // d/dx (x*2) = 2
        let y1 = arithmetic::mul(&x, &two).unwrap();
        backward(&y1, Some(ones())).unwrap();
        for &v in get_gradient(&x).unwrap().data().as_f32_slice().unwrap() {
            assert_eq!(v, 2.0);
        }

        // Second pass, no clear: d/dx (x*3) = 3, accumulates onto the 2 -> 5
        let y2 = arithmetic::mul(&x, &three).unwrap();
        backward(&y2, Some(ones())).unwrap();
        for &v in get_gradient(&x).unwrap().data().as_f32_slice().unwrap() {
            assert_eq!(v, 5.0);
        }

        // Clearing per-tensor grad resets accumulation.
        clear_gradient(&x);
        let y3 = arithmetic::mul(&x, &two).unwrap();
        backward(&y3, Some(ones())).unwrap();
        for &v in get_gradient(&x).unwrap().data().as_f32_slice().unwrap() {
            assert_eq!(v, 2.0);
        }
        clear_graph().unwrap();
    }

    #[test]
    fn test_cross_entropy_records_only_its_analytical_node() {
        clear_graph().unwrap();
        let logits = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, -1.0], Device::cpu())),
            Shape::new(vec![1, 2]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let targets = Tensor::new(
            Arc::new(TensorData::from_vec_f32(vec![1.0, 0.0], Device::cpu())),
            Shape::new(vec![1, 2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let loss = crate::ops::loss::cross_entropy_loss(&logits, &targets, "mean").unwrap();
        // The custom loss plus its differentiable logits input. Targets are a
        // saved value, not a differentiable graph edge, and primitive forward
        // operations must not leave orphan nodes behind.
        assert_eq!(graph_node_count(), 2);
        assert!(get_gradient(&loss).is_none());
        clear_graph().unwrap();
    }

    #[test]
    fn test_repeated_forward_under_no_grad_does_not_grow_the_graph() {
        // Inference loops must not record graph nodes at all under
        // `NoGradGuard`: the results below are held for the whole loop, and
        // anything recorded would be kept alive with them.
        clear_graph().unwrap();

        let x = Tensor::ones(
            Shape::new(vec![4, 4]),
            DataType::Float32,
            Device::cpu(),
            true,
        );

        let mut kept = Vec::new();
        let after_first = {
            let _guard = NoGradGuard::new();
            let y = activation::relu(&arithmetic::mul(&x, &x).unwrap()).unwrap();
            kept.push(reduction::sum(&y, None, false).unwrap());
            graph_entry_count()
        };

        for _ in 0..50 {
            let _guard = NoGradGuard::new();
            let y = activation::relu(&arithmetic::mul(&x, &x).unwrap()).unwrap();
            kept.push(reduction::sum(&y, None, false).unwrap());
        }

        assert_eq!(
            graph_entry_count(),
            after_first,
            "no_grad forward passes must record nothing"
        );
        clear_graph().unwrap();
    }

    #[test]
    fn test_repeated_backward_does_not_grow_the_graph() {
        // A training step consumes the graph, so iterating forward/backward
        // must reach a steady node count rather than climbing every step.
        clear_graph().unwrap();

        let x = Tensor::ones(
            Shape::new(vec![4, 4]),
            DataType::Float32,
            Device::cpu(),
            true,
        );

        let step = || {
            let y = activation::relu(&arithmetic::mul(&x, &x).unwrap()).unwrap();
            let loss = reduction::sum(&y, None, false).unwrap();
            loss.backward(None).unwrap();
            zero_gradients();
            clear_graph().unwrap();
            graph_node_count()
        };

        let after_first = step();
        for _ in 0..50 {
            assert_eq!(
                step(),
                after_first,
                "forward/backward steps must not accumulate nodes"
            );
        }
        clear_graph().unwrap();
    }

    /// A pass-through gradient shares the incoming buffer rather than copying
    /// it, and the sharing has to survive both things that write into a
    /// gradient map: a second branch accumulating onto the same input, and the
    /// node's own gradient staying readable afterwards.
    #[test]
    fn test_a_pass_through_gradient_shares_the_buffer_it_was_given() {
        clear_graph().unwrap();

        let leaf = Tensor::ones(Shape::new(vec![4]), DataType::Float64, Device::cpu(), true);
        let copy = leaf.deep_clone().unwrap();

        // Two paths to `leaf`: one through the copy, one direct. The copy's
        // gradient is `3` and the leaf's is `3 + 1`, so an accumulation that
        // wrote into a shared buffer would show up in both.
        let mut three_data = TensorData::zeros(4, DataType::Float64);
        three_data.as_f64_slice_mut().unwrap().fill(3.0);
        let three = Tensor::new(
            Arc::new(three_data),
            Shape::new(vec![4]),
            DataType::Float64,
            Device::cpu(),
            false,
        );
        let scaled = arithmetic::mul(&copy, &three).unwrap();
        let total = arithmetic::add(
            &reduction::sum(&scaled, None, false).unwrap(),
            &reduction::sum(&leaf, None, false).unwrap(),
        )
        .unwrap();

        let seed = Tensor::ones(total.shape().clone(), total.dtype(), total.device(), false);
        let grads = backward_collect(&total, Some(seed)).unwrap();

        let leaf_grad = grads.get(&leaf.id()).expect("leaf gradient");
        assert_eq!(leaf_grad.data().as_f64_slice().unwrap(), &[4.0; 4]);

        let copy_grad = grads.get(&copy.id()).expect("copy gradient");
        assert_eq!(copy_grad.data().as_f64_slice().unwrap(), &[3.0; 4]);

        clear_graph().unwrap();
    }

    #[test]
    fn test_concat_frozen_inputs_receive_no_gradient() {
        clear_graph().unwrap();

        let trainable = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            true,
        );
        let frozen = Tensor::ones(
            Shape::new(vec![2, 2]),
            DataType::Float32,
            Device::cpu(),
            false,
        );

        let out = crate::ops::shape_ops::concatenate(&[&trainable, &frozen], 0).unwrap();
        let grad = Tensor::ones(out.shape().clone(), out.dtype(), out.device(), false);
        let grads = backward_collect(&out, Some(grad)).unwrap();

        let trainable_grad = grads.get(&trainable.id()).expect("trainable grad");
        assert_eq!(trainable_grad.shape().dims(), &[2, 2]);
        assert!(!grads.contains_key(&frozen.id()));

        clear_graph().unwrap();
    }
}
