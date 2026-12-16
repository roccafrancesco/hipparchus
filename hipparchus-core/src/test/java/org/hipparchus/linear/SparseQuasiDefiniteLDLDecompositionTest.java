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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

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

    /** Update diagonal and off-diagonal entries while preserving another solver. */
    @Test
    void testRefactorInPlace() {
        final CompressedSparseColumnMatrix upper = CompressedSparseColumnMatrix.builder(3, 3)
                .add(0, 0, 4.0).add(0, 1, 1.0).add(1, 1, -2.0).add(1, 2, 1.0).add(2, 2, 3.0).build();
        final SparseQuasiDefiniteLDLDecomposer decomposer = new SparseQuasiDefiniteLDLDecomposer(true);
        final SparseQuasiDefiniteLDLDecomposition.Factorization first = decomposer.decompose(upper);
        final SparseQuasiDefiniteLDLDecomposition.Factorization factors = decomposer.decompose(upper);
        for (final double c : new double[] {1.0, 0.0, -2.0, 0.5}) {
            final double d = 2.0 + c * c;
            upper.setEntry(0, 1, c);
            upper.setEntry(1, 1, -d);
            decomposer.refactorInPlace(upper, factors);
            assertEquals(2, factors.getPositivePivotCount());
            final RealVector b = new ArrayRealVector(new double[] {4 - 2 * c, c + 2 * d + 3, 7});
            final RealVector x = factors.solve(b);
            close(1.0, x.getEntry(0));
            close(-2.0, x.getEntry(1));
            close(3.0, x.getEntry(2));
        }
        close(-2.0, first.solve(new ArrayRealVector(new double[] {2, 8, 7})).getEntry(1));
    }

    /** Reject incomplete factors and recover from a zero pivot. */
    @Test
    void testRefactorInPlaceRecovery() {
        final CompressedSparseColumnMatrix matrix = diagonal(2.0, -3.0);
        final SparseQuasiDefiniteLDLDecomposer decomposer = new SparseQuasiDefiniteLDLDecomposer();
        final SparseQuasiDefiniteLDLDecomposition.Factorization factors = decomposer.decompose(matrix);
        final RealVector b = new ArrayRealVector(new double[] {4.0, -9.0});
        matrix.setEntry(1, 1, 0.0);
        assertThrows(MathIllegalArgumentException.class, () -> decomposer.refactorInPlace(matrix, factors));
        assertFalse(factors.isNonSingular());
        assertThrows(MathIllegalStateException.class, () -> factors.solve(b));
        assertThrows(MathIllegalStateException.class, factors::getD);
        matrix.setEntry(1, 1, 3.0);
        decomposer.refactorInPlace(matrix, factors);
        assertEquals(2, factors.getPositivePivotCount());
        close(-3.0, factors.solve(b).getEntry(1));
    }

    /** Reject incompatible inputs before overwriting the factors. */
    @Test
    void testRefactorInPlacePattern() {
        final CompressedSparseColumnMatrix upper = diagonal(2.0, -3.0);
        final SparseQuasiDefiniteLDLDecomposer decomposer = new SparseQuasiDefiniteLDLDecomposer(true);
        final SparseQuasiDefiniteLDLDecomposition.Factorization factors = decomposer.decompose(upper);
        final SparseQuasiDefiniteLDLDecomposition.Factorization other =
                new SparseQuasiDefiniteLDLDecomposer(true).decompose(upper);
        assertThrows(MathIllegalArgumentException.class, () -> decomposer.refactorInPlace(upper, other));
        upper.setEntry(0, 1, 1.0);
        assertThrows(MathIllegalArgumentException.class, () -> decomposer.refactorInPlace(upper, factors));
        close(2.0, factors.solve(new ArrayRealVector(new double[] {4.0, -9.0})).getEntry(0));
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
