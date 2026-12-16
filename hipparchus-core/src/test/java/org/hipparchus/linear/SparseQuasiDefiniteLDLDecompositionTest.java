/*
 * Licensed to the Hipparchus project under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The Hipparchus project licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.hipparchus.linear;

import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.exception.MathIllegalStateException;
import org.junit.jupiter.api.Test;

/** Tests symbolic and numerical sparse LDL factorization. */
class SparseQuasiDefiniteLDLDecompositionTest {

    /** Test that numerical factorizations own their coefficients independently. */
    @Test
    void testIndependentNumericalFactors() {
        final CompressedSparseColumnMatrix upper = diagonal(2.0, -3.0);
        final SparseQuasiDefiniteLDLDecomposition decomposition =
                SparseQuasiDefiniteLDLDecomposition.fromUpperTriangle(upper, null);
        final SparseQuasiDefiniteLDLDecomposition.Factorization first = decomposition.getSolver();
        final RealVector b = new ArrayRealVector(new double[] {4.0, -9.0});
        close(2.0, first.solve(b).getEntry(0));
        close(3.0, first.solve(b).getEntry(1));
        if (first.getPositivePivotCount() != 1 || first.getNegativePivotCount() != 1) {
            throw new AssertionError("Unexpected inertia");
        }
        final SparseQuasiDefiniteLDLDecomposition.Factorization second =
                decomposition.refactorUpperTriangle(diagonal(4.0, -6.0));
        close(1.0, second.solve(b).getEntry(0));
        close(1.5, second.solve(b).getEntry(1));
        close(2.0, first.solve(b).getEntry(0));
        close(3.0, first.solve(b).getEntry(1));
    }

    /** Test that a symbolic factorization rejects an unrequested numerical solver. */
    @Test
    void testSymbolicOnly() {
        final SparseQuasiDefiniteLDLDecomposition symbolic =
                SparseQuasiDefiniteLDLDecomposition.analyzeUpperTriangle(diagonal(2.0, -3.0), null);
        try {
            symbolic.getSolver();
            throw new AssertionError("Expected a state exception");
        } catch (MathIllegalStateException expected) {
            // No numerical factorization was requested.
        }
    }

    /** Test rejection of a changed compressed sparse column pattern. */
    @Test
    void testPatternChangeRejected() {
        final SparseQuasiDefiniteLDLDecomposition decomposition =
                SparseQuasiDefiniteLDLDecomposition.fromUpperTriangle(diagonal(2.0, -3.0), null);
        final CompressedSparseColumnMatrix changed = new CompressedSparseColumnMatrix(2, 2,
                new int[] {0, 1, 3}, new int[] {0, 0, 1}, new double[] {2.0, 1.0, -3.0});
        try {
            decomposition.refactorUpperTriangle(changed);
            throw new AssertionError("Changed pattern accepted");
        } catch (MathIllegalArgumentException expected) {
            // A new symbolic analysis is required.
        }
    }

    /** Build an upper-triangular two-by-two matrix with diagonal storage. */
    private static CompressedSparseColumnMatrix diagonal(final double a, final double b) {
        return new CompressedSparseColumnMatrix(2, 2, new int[] {0, 1, 2},
                                                new int[] {0, 1}, new double[] {a, b});
    }

    /** Compare a computed value with an analytic solution. */
    private static void close(final double expected, final double actual) {
        if (!(Math.abs(expected - actual) < 1.0e-12)) {
            throw new AssertionError(expected + " != " + actual);
        }
    }
}
