package org.jwcarman.netwerx.tensor.nd;

import org.junit.jupiter.api.DisplayNameGeneration;
import org.junit.jupiter.api.DisplayNameGenerator.ReplaceUnderscores;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.jwcarman.netwerx.tensor.Distribution;
import org.jwcarman.netwerx.tensor.Shape;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

@DisplayNameGeneration(ReplaceUnderscores.class)
class NdArrayTensorRandomTest {

    private final NdArrayTensorFactory factory = new NdArrayTensorFactory();

    @Nested
    class Reproducibility {

        @Test
        void the_same_seed_produces_identical_tensors() {
            var a = factory.random(Distribution.UNIFORM, 42L, 3, 4);
            var b = factory.random(Distribution.UNIFORM, 42L, 3, 4);
            assertThat(a.shape()).isEqualTo(Shape.of(3, 4));
            assertThat(a.isCloseTo(b, 0.0)).isTrue();
        }

        @Test
        void different_seeds_produce_different_tensors() {
            var a = factory.random(Distribution.UNIFORM, 42L, 3, 4);
            var b = factory.random(Distribution.UNIFORM, 43L, 3, 4);
            assertThat(a.isCloseTo(b, 0.0)).isFalse();
        }

        @Test
        void bernoulli_is_reproducible_for_a_fixed_seed() {
            var a = factory.bernoulli(0.5, 7L, 4, 4);
            var b = factory.bernoulli(0.5, 7L, 4, 4);
            assertThat(a.isCloseTo(b, 0.0)).isTrue();
        }

        @Test
        void standard_normal_is_reproducible_for_a_fixed_seed() {
            var a = factory.random(Distribution.STANDARD_NORMAL, 99L, 3, 4);
            var b = factory.random(Distribution.STANDARD_NORMAL, 99L, 3, 4);
            assertThat(a.isCloseTo(b, 0.0)).isTrue();
        }
    }

    @Nested
    class Uniform {

        @Test
        void values_fall_in_the_unit_interval() {
            var sample = factory.random(Distribution.UNIFORM, 1L, 10_000).reshape(10_000);
            double max = sample.max(0, false).item();
            double min = sample.negate().max(0, false).negate().item();
            assertThat(min).isGreaterThanOrEqualTo(0.0);
            assertThat(max).isLessThan(1.0);
        }

        @Test
        void has_mean_near_one_half() {
            var sample = factory.random(Distribution.UNIFORM, 2L, 100_000).reshape(100_000);
            assertThat(sample.mean(0, false).item()).isCloseTo(0.5, within(0.02));
        }
    }

    @Nested
    class StandardNormal {

        @Test
        void has_mean_near_zero_and_variance_near_one() {
            var sample = factory.random(Distribution.STANDARD_NORMAL, 3L, 100_000).reshape(100_000);
            assertThat(sample.mean(0, false).item()).isCloseTo(0.0, within(0.02));
            assertThat(sample.variance(0, false).item()).isCloseTo(1.0, within(0.05));
        }
    }

    @Nested
    class Bernoulli {

        @Test
        void produces_only_zeros_and_ones() {
            var sample = factory.bernoulli(0.5, 4L, 5_000).reshape(5_000);
            // x^2 == x holds only for x in {0, 1}
            assertThat(sample.multiply(sample).isCloseTo(sample, 0.0)).isTrue();
        }

        @Test
        void has_mean_near_the_probability() {
            var sample = factory.bernoulli(0.3, 5L, 100_000).reshape(100_000);
            assertThat(sample.mean(0, false).item()).isCloseTo(0.3, within(0.02));
        }

        @Test
        void probability_zero_produces_all_zeros() {
            var sample = factory.bernoulli(0.0, 8L, 1_000).reshape(1_000);
            assertThat(sample.max(0, false).item()).isZero();
        }

        @Test
        void probability_one_produces_all_ones() {
            var sample = factory.bernoulli(1.0, 8L, 1_000).reshape(1_000);
            var min = sample.negate().max(0, false).negate().item();
            assertThat(min).isEqualTo(1.0);
        }

        @Test
        void preserves_the_requested_rank_two_shape() {
            assertThat(factory.bernoulli(0.5, 8L, 2, 3).shape()).isEqualTo(Shape.of(2, 3));
        }

        @Test
        void rejects_a_probability_above_one() {
            assertThatThrownBy(() -> factory.bernoulli(1.5, 1L, 4))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_a_negative_probability() {
            assertThatThrownBy(() -> factory.bernoulli(-0.1, 1L, 4))
                    .isInstanceOf(IllegalArgumentException.class);
        }

        @Test
        void rejects_a_nan_probability() {
            assertThatThrownBy(() -> factory.bernoulli(Double.NaN, 1L, 4))
                    .isInstanceOf(IllegalArgumentException.class);
        }
    }
}
