package org.jwcarman.netwerx.tensor.nd;

import org.jwcarman.netwerx.tensor.Distribution;
import org.jwcarman.netwerx.tensor.Shape;
import org.jwcarman.netwerx.tensor.TensorFactory;

import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.function.DoubleSupplier;

/**
 * Creates {@link NdArrayTensor} instances backed by fresh row-major {@code double[]} buffers.
 */
public final class NdArrayTensorFactory implements TensorFactory<NdArrayTensor> {

    @Override
    public NdArrayTensor zeros(int... shape) {
        Shape s = Shape.of(shape);
        return new NdArrayTensor(s, new double[Math.toIntExact(s.size())]);
    }

    @Override
    public NdArrayTensor filled(double value, int... shape) {
        Shape s = Shape.of(shape);
        double[] data = new double[Math.toIntExact(s.size())];
        Arrays.fill(data, value);
        return new NdArrayTensor(s, data);
    }

    @Override
    public NdArrayTensor of(int[] shape, double[] rowMajorData) {
        // The NdArrayTensor constructor validates the length against the shape.
        return new NdArrayTensor(Shape.of(shape), rowMajorData.clone());
    }

    @Override
    public NdArrayTensor iota(int length) {
        Shape shape = Shape.of(length);
        double[] data = new double[length];
        for (int i = 0; i < length; i++) {
            data[i] = i;
        }
        return new NdArrayTensor(shape, data);
    }

    @Override
    public NdArrayTensor random(Distribution distribution, long seed, int... shape) {
        Shape s = Shape.of(shape);
        var random = new SplittableRandom(seed);
        // Switch expression so adding a Distribution constant is a compile error, not silent zeros.
        DoubleSupplier sampler = switch (distribution) {
            case UNIFORM -> random::nextDouble;
            case STANDARD_NORMAL -> random::nextGaussian;
        };
        double[] data = new double[Math.toIntExact(s.size())];
        for (int i = 0; i < data.length; i++) {
            data[i] = sampler.getAsDouble();
        }
        return new NdArrayTensor(s, data);
    }

    @Override
    public NdArrayTensor bernoulli(double probability, long seed, int... shape) {
        // Negated range test so NaN (all comparisons false) is rejected rather than passing through.
        if (!(probability >= 0.0 && probability <= 1.0)) {
            throw new IllegalArgumentException("probability must be in [0, 1] but was " + probability);
        }
        Shape s = Shape.of(shape);
        double[] data = new double[Math.toIntExact(s.size())];
        var random = new SplittableRandom(seed);
        for (int i = 0; i < data.length; i++) {
            data[i] = random.nextDouble() < probability ? 1.0 : 0.0;
        }
        return new NdArrayTensor(s, data);
    }

}
