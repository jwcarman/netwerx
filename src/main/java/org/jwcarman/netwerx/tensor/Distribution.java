package org.jwcarman.netwerx.tensor;

/**
 * A probability distribution a {@link TensorFactory} can draw random tensors from.
 */
public enum Distribution {

    /**
     * Uniform on the half-open interval {@code [0, 1)}.
     */
    UNIFORM,

    /**
     * Standard normal (mean 0, variance 1).
     */
    STANDARD_NORMAL

}
