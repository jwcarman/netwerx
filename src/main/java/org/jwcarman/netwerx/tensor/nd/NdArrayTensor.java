package org.jwcarman.netwerx.tensor.nd;

import org.jwcarman.netwerx.tensor.Shape;
import org.jwcarman.netwerx.tensor.Tensor;

/**
 * The dependency-free reference {@link Tensor} backend: a row-major {@code double[]} flat buffer
 * paired with a {@link Shape}. It implements every primitive op with plain, easily-audited Java so
 * it can serve as the correctness oracle that faster backends are validated against.
 *
 * <p>Instances are immutable: operations never mutate the buffer, so structural views such as
 * {@link #reshape(int...)} can safely share it.</p>
 */
public final class NdArrayTensor implements Tensor<NdArrayTensor> {

// ------------------------------ FIELDS ------------------------------

    private final Shape shape;
    private final double[] data;

// --------------------------- CONSTRUCTORS ---------------------------

    NdArrayTensor(Shape shape, double[] data) {
        if (data.length != shape.size()) {
            throw new IllegalArgumentException(
                    "Shape " + shape + " requires " + shape.size() + " elements but got " + data.length);
        }
        this.shape = shape;
        this.data = data;
    }

// -------------------------- OTHER METHODS ---------------------------

    @Override
    public Shape shape() {
        return shape;
    }

    @Override
    public NdArrayTensor reshape(int... dimensions) {
        Shape newShape = Shape.of(dimensions);
        if (newShape.size() != shape.size()) {
            throw new IllegalArgumentException(
                    "Cannot reshape " + shape + " (" + shape.size() + " elements) to " + newShape
                            + " (" + newShape.size() + " elements)");
        }
        return new NdArrayTensor(newShape, data);
    }

    @Override
    public double valueAt(int... coordinates) {
        return data[shape.flatIndex(coordinates)];
    }

    @Override
    public double item() {
        if (shape.size() != 1L) {
            throw new IllegalStateException(
                    "item() requires a single-element tensor but shape " + shape + " has " + shape.size());
        }
        return data[0];
    }

    @Override
    public boolean isCloseTo(NdArrayTensor other, double tolerance) {
        if (!shape.equals(other.shape)) {
            return false;
        }
        for (int i = 0; i < data.length; i++) {
            double a = data[i];
            double b = other.data[i];
            // Double.compare pins exact matches (including NaN==NaN and +Inf==+Inf); the tolerance
            // check is written as !(<=) so that any NaN difference counts as NOT close.
            if (Double.compare(a, b) != 0 && !(Math.abs(a - b) <= tolerance)) {
                return false;
            }
        }
        return true;
    }

}
