// Copyright (c) Soumyadip Sarkar.
// All rights reserved.
//
// This source code is licensed under the Apache-style license found in the
// LICENSE file in the root directory of this source tree.

//! A walk over the places of a few axes, saying where two layouts stand at
//! each: how the distances find the rows an operand broadcast against another
//! meets, and where their gradient goes.

/// The places of a few axes, the last of them fastest, and beside each place
/// where two layouts stand, each moving by a step of its own along each axis.
pub(super) struct Walk {
    axes: Vec<(usize, [usize; 2])>,
}

impl Walk {
    /// Over axes of these extents and steps, any that one step takes both
    /// layouts through made one.
    fn over(axes: impl Iterator<Item = (usize, [usize; 2])>) -> Self {
        let mut joined: Vec<(usize, [usize; 2])> = Vec::new();
        for (extent, steps) in axes.filter(|&(extent, _)| extent != 1) {
            match joined.last_mut() {
                Some((outer, last)) if *last == steps.map(|step| step * extent) => {
                    *outer *= extent;
                    *last = steps;
                }
                _ => joined.push((extent, steps)),
            }
        }
        Self { axes: joined }
    }

    /// Of an operand of extents `own` broadcast to `full`, which `steps` move
    /// along: the walk over the axes that are its own, and the one over those
    /// it is broadcast along.
    pub(super) fn split(own: &[usize], full: &[usize], steps: [&[usize]; 2]) -> [Self; 2] {
        [false, true].map(|across| {
            let axes = (0..full.len()).filter(|&axis| (own[axis] != full[axis]) == across);
            Self::over(axes.map(|axis| (full[axis], steps.map(|steps| steps[axis]))))
        })
    }

    /// How many places there are.
    pub(super) fn len(&self) -> usize {
        self.axes.iter().map(|&(extent, _)| extent).product()
    }

    /// Where the layouts stand at the place `index`.
    pub(super) fn at(&self, mut index: usize) -> [usize; 2] {
        let mut stands = [0; 2];
        for &(extent, steps) in self.axes.iter().rev() {
            let along = index % extent;
            index /= extent;
            for (stand, step) in stands.iter_mut().zip(steps) {
                *stand += along * step;
            }
        }
        stands
    }

    /// Where they stand at the place `start` and each one after it.
    pub(super) fn from(&self, start: usize) -> impl Iterator<Item = [usize; 2]> {
        let (extent, steps) = self.axes.last().copied().unwrap_or((1, [0; 2]));
        let (mut index, mut stands, mut left) = (start, [0; 2], 0);
        std::iter::from_fn(move || {
            if left == 0 {
                stands = self.at(index);
                left = extent - index % extent;
            }
            let found = stands;
            index += 1;
            left -= 1;
            for (stand, step) in stands.iter_mut().zip(steps) {
                *stand += step;
            }
            Some(found)
        })
    }

    /// Where they stand at every place.
    pub(super) fn all(&self) -> impl Iterator<Item = [usize; 2]> {
        self.from(0).take(self.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Shape, Strides};

    fn strides(dims: &[usize]) -> Vec<usize> {
        Strides::from_shape(&Shape::new(dims.to_vec()))
            .as_slice()
            .to_vec()
    }

    /// Axes one step takes both layouts through are walked as one, those of
    /// one place not at all.
    #[test]
    fn axes_in_step_are_joined() {
        let full = [2, 3, 1, 4];
        let own = strides(&full);
        let [walk, across] = Walk::split(&full, &full, [&own, &own]);
        assert_eq!(walk.axes, [(24, [1, 1])]);
        assert_eq!((across.len(), across.all().collect()), (1, vec![[0, 0]]));
        // A second layout with the axes the other way round.
        let turned = [1, 2, 0, 6];
        let [walk, _] = Walk::split(&full, &full, [&own, &turned]);
        assert_eq!(walk.axes, [(2, [12, 1]), (3, [4, 2]), (4, [1, 6])]);
    }

    /// Every place of the full axes is one of the operand's own beside one of
    /// those it is broadcast to, and a walk begun anywhere goes on as one from
    /// the start does.
    #[test]
    fn the_two_walks_meet_every_place_once() {
        let (own, full) = ([2, 1, 3, 1], [2, 5, 3, 4]);
        let shape = Shape::new(own.to_vec());
        let steps = Strides::broadcast(&shape, 4);
        let places = strides(&full);
        let [rows, across] = Walk::split(&own, &full, [steps.as_slice(), &places]);
        assert_eq!((rows.len(), across.len()), (6, 20));
        let mut met = vec![usize::MAX; 120];
        for [row, place] in rows.all() {
            for [step, along] in across.all() {
                assert_eq!(step, 0);
                met[place + along] = row;
            }
        }
        for (place, &row) in met.iter().enumerate() {
            assert_eq!(row, place / 60 * 3 + place / 4 % 3);
        }
        let all: Vec<_> = across.all().collect();
        for start in 0..20 {
            assert_eq!(across.at(start), all[start]);
            let rest: Vec<_> = across.from(start).take(20 - start).collect();
            assert_eq!(rest, all[start..]);
        }
    }
}
