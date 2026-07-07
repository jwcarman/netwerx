package org.jwcarman.netwerx.tensor.nd;

import org.jwcarman.netwerx.tensor.Shape;
import org.jwcarman.netwerx.tensor.Tensor;

import java.util.function.DoubleUnaryOperator;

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

// ----------------------- Elementwise unary ops ----------------------

    @Override
    public NdArrayTensor negate() {
        return map(x -> -x);
    }

    @Override
    public NdArrayTensor exp() {
        return map(Math::exp);
    }

    @Override
    public NdArrayTensor log() {
        return map(Math::log);
    }

    @Override
    public NdArrayTensor sqrt() {
        return map(Math::sqrt);
    }

    @Override
    public NdArrayTensor abs() {
        return map(Math::abs);
    }

    @Override
    public NdArrayTensor reciprocal() {
        return map(x -> 1.0 / x);
    }

    @Override
    public NdArrayTensor pow(double exponent) {
        return map(x -> Math.pow(x, exponent));
    }

    @Override
    public NdArrayTensor plus(double scalar) {
        return map(x -> x + scalar);
    }

    @Override
    public NdArrayTensor times(double scalar) {
        return map(x -> x * scalar);
    }

// ----------------------------- HELPERS ------------------------------

    private NdArrayTensor map(DoubleUnaryOperator op) {
        double[] result = new double[data.length];
        for (int i = 0; i < data.length; i++) {
            result[i] = op.applyAsDouble(data[i]);
        }
        return new NdArrayTensor(shape, result);
    }

}
