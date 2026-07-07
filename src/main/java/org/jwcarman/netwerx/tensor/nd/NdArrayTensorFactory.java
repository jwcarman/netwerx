package org.jwcarman.netwerx.tensor.nd;

import org.jwcarman.netwerx.tensor.Shape;
import org.jwcarman.netwerx.tensor.TensorFactory;

import java.util.Arrays;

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

}
