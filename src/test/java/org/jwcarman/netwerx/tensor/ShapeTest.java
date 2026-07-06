package org.jwcarman.netwerx.tensor;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@DisplayNameGeneration(ReplaceUnderscores.class)
class ShapeTest {

    @Nested
    class Construction {

        @Test
        void of_reports_size_rank_and_dimensions() {
            var shape = Shape.of(2, 3);
            assertThat(shape.size()).isEqualTo(6L);
            assertThat(shape.rank()).isEqualTo(2);
            assertThat(shape.dimensions()).containsExactly(2, 3);
        }

        @Test
        void dimensions_are_defensively_copied() {
            var shape = Shape.of(2, 3);
            int[] dims = shape.dimensions();
            dims[0] = 99;
            assertThat(shape.dimensions()).containsExactly(2, 3);
        }

        @Test
        void rejects_non_positive_dimension() {
            assertThatThrownBy(() -> Shape.of(2, 0))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_element_count_exceeding_addressable_size() {
            assertThatThrownBy(() -> Shape.of(100_000, 100_000))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class Equality {

        @Test
        void equal_dimensions_are_equal_and_share_a_hash_code() {
            assertThat(Shape.of(2, 3))
                    .isEqualTo(Shape.of(2, 3))
                    .hasSameHashCodeAs(Shape.of(2, 3));
        }

        @Test
        void different_dimensions_are_not_equal() {
            assertThat(Shape.of(2, 3)).isNotEqualTo(Shape.of(3, 2));
        }
    }

    @Nested
    class Strides {

        @Test
        void are_row_major() {
            assertThat(Shape.of(2, 3, 4).strides()).containsExactly(12, 4, 1);
        }

        @Test
        void of_a_vector_is_one() {
            assertThat(Shape.of(5).strides()).containsExactly(1);
        }

        @Test
        void are_defensively_copied() {
            var shape = Shape.of(2, 3, 4);
            int[] strides = shape.strides();
            strides[0] = 99;
            assertThat(shape.strides()).containsExactly(12, 4, 1);
        }
    }

    @Nested
    class Broadcasting {

        @Test
        void aligns_trailing_dimensions_with_ones() {
            assertThat(Shape.broadcast(Shape.of(3, 1), Shape.of(1, 4)))
                    .isEqualTo(Shape.of(3, 4));
        }

        @Test
        void prepends_missing_leading_axes() {
            assertThat(Shape.broadcast(Shape.of(5), Shape.of(3, 5)))
                    .isEqualTo(Shape.of(3, 5));
        }

        @Test
        void incompatible_dimensions_throw_with_both_shapes_in_message() {
            assertThatThrownBy(() -> Shape.broadcast(Shape.of(3), Shape.of(4)))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("(3)")
                    .hasMessageContaining("(4)");
        }
    }

    @Nested
    class FlatIndex {

        @Test
        void maps_coordinates_to_row_major_offset() {
            var shape = Shape.of(2, 3, 4);
            assertThat(shape.flatIndex(0, 0, 0)).isZero();
            assertThat(shape.flatIndex(1, 0, 0)).isEqualTo(12);
            assertThat(shape.flatIndex(1, 2, 3)).isEqualTo(12 + 8 + 3);
        }

        @Test
        void rejects_coordinate_out_of_range_naming_axis_and_bound() {
            var shape = Shape.of(2, 4);
            assertThatThrownBy(() -> shape.flatIndex(0, 5))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("axis 1")
                    .hasMessageContaining("bound 4");
        }

        @Test
        void rejects_negative_coordinate() {
            var shape = Shape.of(2, 4);
            assertThatThrownBy(() -> shape.flatIndex(0, -1))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("axis 1");
        }

        @Test
        void rejects_wrong_number_of_coordinates() {
            var shape = Shape.of(2, 3);
            assertThatThrownBy(() -> shape.flatIndex(1))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }

    @Nested
    class TextForm {

        @Test
        void renders_dimensions_in_parentheses() {
            assertThat(Shape.of(2, 3, 4)).hasToString("(2, 3, 4)");
        }
    }
}
