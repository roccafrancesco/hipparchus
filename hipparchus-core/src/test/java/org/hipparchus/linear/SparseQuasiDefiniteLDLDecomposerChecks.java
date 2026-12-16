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

/** Checks for cached sparse LDL decompositions. */
public final class SparseQuasiDefiniteLDLDecomposerChecks {

    /** Utility class. */
    private SparseQuasiDefiniteLDLDecomposerChecks() {
    }

    /** Check structural version changes. */
    static void structureVersion() {
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(2, 2);
        final long version = a.getStructureVersion();
        a.setEntry(0, 0, 2.0);
        check(a.getStructureVersion() != version);
        final long inserted = a.getStructureVersion();
        a.setEntry(0, 0, 3.0);
        a.setEntry(0, 0, 0.0);
        a.setEntry(0, 1, 0.0);
        check(a.getStructureVersion() == inserted);
        a.setEntry(0, 1, 1.0);
        check(a.getStructureVersion() != inserted);

        final CompressedSparseColumnMatrix b = new CompressedSparseColumnMatrix(5, 3,
                new int[] {0, 0, 3, 4}, new int[] {0, 2, 4, 1},
                new double[] {1.0, 2.0, 3.0, 4.0});
        final long initial = b.getStructureVersion();
        check(b.getEntry(4, 0) == 0.0);
        check(b.getEntry(4, 1) == 3.0);
        check(b.getEntry(2, 1) == 2.0);
        check(b.getEntry(3, 1) == 0.0);
        b.setEntry(4, 1, 0.0);
        b.setEntry(2, 1, 7.0);
        b.setEntry(4, 0, 0.0);
        check(b.getStructureVersion() == initial);
        check(b.getStoredEntryCount() == 4);
        check(b.getEntry(4, 1) == 0.0);
        check(b.getEntry(2, 1) == 7.0);
        b.setEntry(3, 1, 8.0);
        final long firstVersion = b.getStructureVersion();
        check(firstVersion != initial);
        b.setEntry(4, 2, 9.0);
        final long secondVersion = b.getStructureVersion();
        check(secondVersion != firstVersion);
        b.setEntry(4, 0, 10.0);
        check(b.getStructureVersion() != secondVersion);
        check(b.getStoredEntryCount() == 7);
        check(b.getEntry(3, 1) == 8.0);
        check(b.getEntry(4, 2) == 9.0);
        check(b.getEntry(4, 0) == 10.0);
    }

    /** Check that numerical updates leave prior solvers valid. */
    static void independentSolvers() {
        final CompressedSparseColumnMatrix a = diagonal(2.0, -3.0);
        final MatrixDecomposer decomposer = new SparseQuasiDefiniteLDLDecomposer(true);
        final DecompositionSolver first = decomposer.decompose(a);
        a.setEntry(0, 0, 4.0);
        final DecompositionSolver second = decomposer.decompose(a);
        assertSolution(first, new double[] {2.0, -3.0});
        assertSolution(second, new double[] {4.0, -3.0});
        a.setEntry(0, 1, 0.5);
        assertSolution(decomposer.decompose(a), new double[] {4.5, -2.5});
        assertSolution(first, new double[] {2.0, -3.0});
        final CompressedSparseColumnMatrix b = diagonal(5.0, -7.0);
        assertSolution(decomposer.decompose(b), new double[] {5.0, -7.0});
        assertSolution(second, new double[] {4.0, -3.0});
    }

    /** Check distinct matrices with the same stored-entry count. */
    static void differentPatterns() {
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(3, 3,
                new int[] {0, 1, 3, 4}, new int[] {0, 0, 1, 2},
                new double[] {4.0, 0.5, -2.0, -3.0});
        final CompressedSparseColumnMatrix b = new CompressedSparseColumnMatrix(3, 3,
                new int[] {0, 1, 2, 4}, new int[] {0, 1, 0, 2},
                new double[] {4.0, -2.0, 0.5, -3.0});
        check(a.getStoredEntryCount() == b.getStoredEntryCount());
        check(a != b);
        final MatrixDecomposer decomposer = new SparseQuasiDefiniteLDLDecomposer(true);
        final DecompositionSolver first = decomposer.decompose(a);
        final DecompositionSolver second = decomposer.decompose(b);
        assertSolution(first, new double[] {4.5, -1.5, -3.0});
        assertSolution(second, new double[] {4.5, -2.0, -2.5});
    }

    /** Check that a failed numerical factorization does not contaminate the workspace. */
    static void failedFactorization() {
        final CompressedSparseColumnMatrix a = diagonal(2.0, -3.0);
        final MatrixDecomposer decomposer = new SparseQuasiDefiniteLDLDecomposer(true);
        final DecompositionSolver first = decomposer.decompose(a);
        a.setEntry(0, 0, 0.0);
        try {
            decomposer.decompose(a);
            throw new AssertionError("Singular matrix accepted");
        } catch (MathIllegalArgumentException expected) {
            // A zero pivot cannot be factored.
        }
        a.setEntry(0, 0, 6.0);
        assertSolution(decomposer.decompose(a), new double[] {6.0, -3.0});
        assertSolution(first, new double[] {2.0, -3.0});
    }

    /** Check the full symmetric matrix contract, including new matrices. */
    static void symmetricMatrices() {
        final MatrixDecomposer decomposer = new SparseQuasiDefiniteLDLDecomposer();
        final CompressedSparseColumnMatrix a = diagonal(2.0, -3.0);
        a.setEntry(0, 1, 0.5);
        a.setEntry(1, 0, 0.5);
        assertSolution(decomposer.decompose(a), new double[] {2.5, -2.5});
        a.setEntry(0, 1, 0.75);
        try {
            decomposer.decompose(a);
            throw new AssertionError("Nonsymmetric matrix accepted");
        } catch (MathIllegalArgumentException expected) {
            // Both triangles must agree.
        }
        a.setEntry(1, 0, 0.75);
        assertSolution(decomposer.decompose(a), new double[] {2.75, -2.25});
        final RealMatrix b = MatrixUtils.createRealMatrix(2, 2);
        b.setEntry(0, 0, 3.0);
        b.setEntry(0, 1, 1.0);
        b.setEntry(1, 0, 1.0);
        b.setEntry(1, 1, -4.0);
        assertSolution(decomposer.decompose(b), new double[] {4.0, -3.0});
    }

    /**
     * Create a diagonal CSC matrix.
     * @param d0 first diagonal entry
     * @param d1 second diagonal entry
     * @return matrix
     */
    private static CompressedSparseColumnMatrix diagonal(final double d0, final double d1) {
        return new CompressedSparseColumnMatrix(2, 2, new int[] {0, 1, 2},
                                               new int[] {0, 1}, new double[] {d0, d1});
    }

    /**
     * Check the solution for a right-hand side corresponding to a vector of ones.
     * @param solver decomposition solver
     * @param rhs right-hand side
     */
    private static void assertSolution(final DecompositionSolver solver, final double[] rhs) {
        final RealVector x = solver.solve(new ArrayRealVector(rhs, false));
        check(x.subtract(new ArrayRealVector(rhs.length, 1.0)).getLInfNorm() <= 1.0e-14);
    }

    /**
     * Check an assertion.
     * @param condition expected condition
     */
    private static void check(final boolean condition) {
        if (!condition) {
            throw new AssertionError("Sparse LDL decomposer check failed");
        }
    }

    /**
     * Run all checks.
     * @param args unused arguments
     */
    public static void main(final String[] args) {
        structureVersion();
        independentSolvers();
        differentPatterns();
        failedFactorization();
        symmetricMatrices();
    }
}
