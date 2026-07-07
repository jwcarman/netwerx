package org.jwcarman.netwerx.tensor.nd;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Shape;

import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorMovementTest {

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    private NdArrayTensor of(int[] shape, double... data) {
        return factory.of(shape, data);
    }

    private NdArrayTensor iota(int[] shape) {
        int size = 1;
        for (int dim : shape) {
            size *= dim;
        }
        double[] data = new double[size];
        for (int i = 0; i < size; i++) {
            data[i] = i;
        }
        return factory.of(shape, data);
    }

    @Nested
    class Permute {

        @Test
        void transposes_a_matrix_with_reversed_order() {
            var transposed = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6).permute(1, 0);
            assertThat(transposed.shape()).isEqualTo(Shape.of(3, 2));
            assertThat(transposed.valueAt(0, 0)).isEqualTo(1.0);
            assertThat(transposed.valueAt(0, 1)).isEqualTo(4.0);
            assertThat(transposed.valueAt(2, 1)).isEqualTo(6.0);
        }

        @Test
        void reorders_a_rank_three_tensor() {
            var permuted = iota(new int[]{2, 3, 4}).permute(2, 0, 1);
            assertThat(permuted.shape()).isEqualTo(Shape.of(4, 2, 3));
            // result(a0,a1,a2) = source(a1, a2, a0)
            assertThat(permuted.valueAt(0, 0, 0)).isEqualTo(0.0);
            assertThat(permuted.valueAt(1, 0, 0)).isEqualTo(1.0);
            assertThat(permuted.valueAt(3, 1, 2)).isEqualTo(23.0);
        }

        @Test
        void produces_a_contiguous_result_usable_by_matmul() {
            // permute must materialize (not a strided view) so matmul stays valid on it
            var a = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            var product = a.permute(1, 0).matmul(a);   // (3,2) . (2,3) -> (3,3)
            assertThat(product.shape()).isEqualTo(Shape.of(3, 3));
            assertThat(product.valueAt(0, 0)).isEqualTo(1.0 * 1 + 4.0 * 4);   // 17
        }

        @Test
        void rejects_an_order_that_is_not_a_permutation() {
            assertThatThrownBy(() -> of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6).permute(0, 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_an_order_of_the_wrong_length() {
            assertThatThrownBy(() -> of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6).permute(0))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class BroadcastTo {

        @Test
        void repeats_a_row_vector_across_rows() {
            var broadcast = of(new int[]{3}, 1, 2, 3).broadcastTo(2, 3);
            assertThat(broadcast.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(broadcast.valueAt(0, 1)).isEqualTo(2.0);
            assertThat(broadcast.valueAt(1, 2)).isEqualTo(3.0);
        }

        @Test
        void repeats_an_interior_size_one_axis() {
            var broadcast = of(new int[]{2, 1}, 5, 6).broadcastTo(2, 3);
            assertThat(broadcast.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(broadcast.valueAt(0, 2)).isEqualTo(5.0);
            assertThat(broadcast.valueAt(1, 0)).isEqualTo(6.0);
        }

        @Test
        void broadcasting_to_the_same_shape_is_a_copy() {
            var broadcast = of(new int[]{2, 2}, 1, 2, 3, 4).broadcastTo(2, 2);
            assertThat(broadcast.valueAt(1, 1)).isEqualTo(4.0);
        }

        @Test
        void rejects_a_target_that_is_not_a_broadcast() {
            assertThatThrownBy(() -> of(new int[]{3}, 1, 2, 3).broadcastTo(2, 4))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_a_target_of_lower_rank() {
            assertThatThrownBy(() -> of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6).broadcastTo(3))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class Slice {

        @Test
        void extracts_a_half_open_range_along_an_axis() {
            var sliced = of(new int[]{2, 4}, 1, 2, 3, 4, 5, 6, 7, 8).slice(1, 1, 3);
            assertThat(sliced.shape()).isEqualTo(Shape.of(2, 2));
            assertThat(sliced.valueAt(0, 0)).isEqualTo(2.0);
            assertThat(sliced.valueAt(0, 1)).isEqualTo(3.0);
            assertThat(sliced.valueAt(1, 0)).isEqualTo(6.0);
            assertThat(sliced.valueAt(1, 1)).isEqualTo(7.0);
        }

        @Test
        void rejects_an_out_of_range_range() {
            assertThatThrownBy(() -> of(new int[]{2, 4}, 1, 2, 3, 4, 5, 6, 7, 8).slice(1, 2, 5))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_an_empty_range() {
            assertThatThrownBy(() -> of(new int[]{2, 4}, 1, 2, 3, 4, 5, 6, 7, 8).slice(1, 2, 2))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class Pad {

        @Test
        void surrounds_the_axis_with_zeros() {
            var padded = of(new int[]{2, 2}, 1, 2, 3, 4).pad(1, 1, 2);
            assertThat(padded.shape()).isEqualTo(Shape.of(2, 5));
            assertThat(padded.valueAt(0, 0)).isZero();
            assertThat(padded.valueAt(0, 1)).isEqualTo(1.0);
            assertThat(padded.valueAt(0, 2)).isEqualTo(2.0);
            assertThat(padded.valueAt(0, 3)).isZero();
            assertThat(padded.valueAt(0, 4)).isZero();
            assertThat(padded.valueAt(1, 1)).isEqualTo(3.0);
            assertThat(padded.valueAt(1, 2)).isEqualTo(4.0);
        }

        @Test
        void with_zero_pads_is_a_copy() {
            var padded = of(new int[]{2, 2}, 1, 2, 3, 4).pad(0, 0, 0);
            assertThat(padded.shape()).isEqualTo(Shape.of(2, 2));
            assertThat(padded.valueAt(1, 1)).isEqualTo(4.0);
        }

        @Test
        void rejects_negative_pad_counts() {
            assertThatThrownBy(() -> of(new int[]{2, 2}, 1, 2, 3, 4).pad(1, -1, 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class Concat {

        @Test
        void joins_two_tensors_along_an_axis() {
            var a = of(new int[]{2, 2}, 1, 2, 3, 4);
            var b = of(new int[]{2, 1}, 9, 10);
            var joined = a.concat(List.of(b), 1);
            assertThat(joined.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(joined.valueAt(0, 2)).isEqualTo(9.0);
            assertThat(joined.valueAt(1, 2)).isEqualTo(10.0);
            assertThat(joined.valueAt(0, 0)).isEqualTo(1.0);
        }

        @Test
        void joins_three_tensors_along_axis_zero() {
            var a = of(new int[]{1, 2}, 1, 2);
            var b = of(new int[]{2, 2}, 3, 4, 5, 6);
            var c = of(new int[]{1, 2}, 7, 8);
            var joined = a.concat(List.of(b, c), 0);
            assertThat(joined.shape()).isEqualTo(Shape.of(4, 2));
            assertThat(joined.valueAt(0, 0)).isEqualTo(1.0);
            assertThat(joined.valueAt(1, 1)).isEqualTo(4.0);
            assertThat(joined.valueAt(3, 0)).isEqualTo(7.0);
        }

        @Test
        void rejects_mismatched_non_axis_dimensions() {
            var a = of(new int[]{2, 2}, 1, 2, 3, 4);
            var b = of(new int[]{3, 1}, 9, 10, 11);
            assertThatThrownBy(() -> a.concat(List.of(b), 1))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_a_rank_mismatch() {
            var a = of(new int[]{2, 2}, 1, 2, 3, 4);
            var b = of(new int[]{2}, 9, 10);
            assertThatThrownBy(() -> a.concat(List.of(b), 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class Stack {

        @Test
        void introduces_a_new_axis() {
            var a = of(new int[]{3}, 1, 2, 3);
            var b = of(new int[]{3}, 4, 5, 6);
            var stacked = a.stack(List.of(b), 0);
            assertThat(stacked.shape()).isEqualTo(Shape.of(2, 3));
            assertThat(stacked.valueAt(0, 0)).isEqualTo(1.0);
            assertThat(stacked.valueAt(1, 2)).isEqualTo(6.0);
        }

        @Test
        void can_stack_along_a_trailing_axis() {
            var a = of(new int[]{3}, 1, 2, 3);
            var b = of(new int[]{3}, 4, 5, 6);
            var stacked = a.stack(List.of(b), 1);
            assertThat(stacked.shape()).isEqualTo(Shape.of(3, 2));
            assertThat(stacked.valueAt(0, 0)).isEqualTo(1.0);
            assertThat(stacked.valueAt(0, 1)).isEqualTo(4.0);
            assertThat(stacked.valueAt(2, 1)).isEqualTo(6.0);
        }

        @Test
        void stacks_three_tensors() {
            var a = of(new int[]{2}, 1, 2);
            var b = of(new int[]{2}, 3, 4);
            var c = of(new int[]{2}, 5, 6);
            var stacked = a.stack(List.of(b, c), 0);
            assertThat(stacked.shape()).isEqualTo(Shape.of(3, 2));
            assertThat(stacked.valueAt(2, 0)).isEqualTo(5.0);
            assertThat(stacked.valueAt(2, 1)).isEqualTo(6.0);
        }

        @Test
        void rejects_an_out_of_range_new_axis() {
            var a = of(new int[]{3}, 1, 2, 3);
            var b = of(new int[]{3}, 4, 5, 6);
            assertThatThrownBy(() -> a.stack(List.of(b), 3))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_mismatched_shapes() {
            var a = of(new int[]{3}, 1, 2, 3);
            var b = of(new int[]{2}, 4, 5);
            assertThatThrownBy(() -> a.stack(List.of(b), 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class Immutability {

        @Test
        void movement_ops_do_not_mutate_the_source() {
            var source = of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6);
            source.permute(1, 0);
            source.broadcastTo(2, 2, 3);
            source.slice(1, 0, 2);
            source.pad(0, 1, 1);
            source.concat(List.of(source), 0);
            source.stack(List.of(source), 0);
            assertThat(source.isCloseTo(of(new int[]{2, 3}, 1, 2, 3, 4, 5, 6), 0.0)).isTrue();
        }
    }
}
