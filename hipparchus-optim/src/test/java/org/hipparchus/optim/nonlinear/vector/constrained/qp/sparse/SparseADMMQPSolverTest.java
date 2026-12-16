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

package org.hipparchus.optim.nonlinear.vector.constrained.qp.sparse;

import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.linear.Array2DRowRealMatrix;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.BlockRealMatrix;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.DiagonalMatrix;
import org.hipparchus.linear.OpenMapRealMatrix;
import org.hipparchus.linear.OpenMapRealVector;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.optim.InitialGuess;
import org.hipparchus.optim.MaxIter;
import org.hipparchus.optim.SimpleBounds;
import org.hipparchus.optim.nonlinear.scalar.ObjectiveFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.Constraint;
import org.hipparchus.optim.nonlinear.vector.constrained.LagrangeSolution;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearBoundedConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearEqualityConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearInequalityConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.QuadraticFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPOption;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPSolver;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Deterministic API regression checks. */
class SparseADMMQPSolverTest {

    /** Check the bounded-QP API, multipliers, and independent ADMM budget. */
    private static void bounded(final boolean refine) {
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setRefineIteration(refine);
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final CompressedSparseColumnMatrix p = new CompressedSparseColumnMatrix(1, 1);
        p.setEntry(0, 0, 2.0);
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(p, new ArrayRealVector(new double[] {-4.0}), 0.0));
        final SimpleBounds bounds = new SimpleBounds(new double[] {0.0}, new double[] {1.0});
        final LagrangeSolution sol = solver.optimize(objective, bounds, options);
        assertTrue(solver.isConverged(), solver.getTerminationStatus().toString());
        assertEquals(1.0, sol.getX().getEntry(0), 1e-9);
        assertEquals(2.0, sol.getLambda().getEntry(0), 3e-9);
        assertEquals(-3.0, sol.getValue(), 3e-9);
        solver.optimize(objective, bounds, options, new MaxIter(1));
        assertEquals(1, solver.getIterations());
        assertEquals(SparseADMMQPSolver.TerminationStatus.MAX_ITERATIONS, solver.getTerminationStatus());
    }

    /** Verify the equality multiplier convention of LagrangeSolution. */
    @Test
    void testEqualityMultiplier() {
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final CompressedSparseColumnMatrix p = new CompressedSparseColumnMatrix(1, 1);
        p.setEntry(0, 0, 2.0);
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(1, 1);
        a.setEntry(0, 0, 1.0);
        final RealVector q = new ArrayRealVector(new double[] {-4.0});
        final LagrangeSolution sol = solver.optimize(new ObjectiveFunction(new QuadraticFunction(p, q, 0.0)),
                new LinearEqualityConstraint(a, new ArrayRealVector(new double[] {3.0})));
        assertTrue(solver.isConverged(), solver.getTerminationStatus().toString());
        assertEquals(3.0, sol.getX().getEntry(0), 1e-9);
        assertEquals(2.0, sol.getLambda().getEntry(0), 3e-9);
    }

    /**
     * Create one sparse row selecting a coordinate.
     * @param dimension number of variables
     * @param coordinate selected coordinate
     * @return one-row constraint matrix
     */
    private static CompressedSparseColumnMatrix coordinateRow(final int dimension, final int coordinate) {
        final CompressedSparseColumnMatrix row = new CompressedSparseColumnMatrix(1, dimension);
        row.setEntry(0, coordinate, 1.0);
        return row;
    }

    /**
     * Check that a later block replaces an earlier block of the same type.
     * @param first earlier block restricting the first coordinate
     * @param last retained block restricting the second coordinate
     * @param expectedY expected second coordinate
     * @param expectedMultiplier expected multiplier of the retained row
     */
    private static void checkLastConstraint(final Constraint first, final Constraint last,
                                           final double expectedY, final double expectedMultiplier) {
        final CompressedSparseColumnMatrix h = new CompressedSparseColumnMatrix(2, 2);
        h.setEntry(0, 0, 2.0);
        h.setEntry(1, 1, 2.0);
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(
                h, new ArrayRealVector(new double[] {-4.0, -6.0}), 0.0));
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution solution = solver.optimize(objective, first, last);
        assertTrue(solver.isConverged());
        assertEquals(1, solution.getLambda().getDimension());
        assertEquals(1, solver.getLastProjectedPoint().getDimension());
        assertEquals(2.0, solution.getX().getEntry(0), 1e-9);
        assertEquals(expectedY, solution.getX().getEntry(1), 1e-9);
        assertEquals(expectedMultiplier, solution.getLambda().getEntry(0), 3e-9);
        assertEquals(expectedY, solver.getLastProjectedPoint().getEntry(0), 1e-9);
    }

    /** Verify that the last equality argument is the retained equality block. */
    @Test
    void testLastEqualityBlockWins() {
        checkLastConstraint(
                new LinearEqualityConstraint(coordinateRow(2, 0), new ArrayRealVector(1, 0.0)),
                new LinearEqualityConstraint(coordinateRow(2, 1), new ArrayRealVector(1, 1.0)),
                1.0, -4.0);
    }

    /** Verify that the last inequality argument is the retained inequality block. */
    @Test
    void testLastInequalityBlockWins() {
        checkLastConstraint(
                new LinearInequalityConstraint(coordinateRow(2, 0), new ArrayRealVector(1, 3.0)),
                new LinearInequalityConstraint(coordinateRow(2, 1), new ArrayRealVector(1, 4.0)),
                4.0, 2.0);
    }

    /** Verify that the last bounded argument is the retained bounded block. */
    @Test
    void testLastBoundedBlockWins() {
        checkLastConstraint(
                new LinearBoundedConstraint(coordinateRow(2, 0),
                        new ArrayRealVector(1, 0.0), new ArrayRealVector(1, 1.0)),
                new LinearBoundedConstraint(coordinateRow(2, 1),
                        new ArrayRealVector(1, 0.0), new ArrayRealVector(1, 2.0)),
                2.0, 2.0);
    }

    /** Check coexistence and equality/inequality/bounded output order. */
    @Test
    void testDistinctConstraintTypesAndOrder() {
        final CompressedSparseColumnMatrix h = new CompressedSparseColumnMatrix(3, 3);
        for (int i = 0; i < 3; ++i) {
            h.setEntry(i, i, 2.0);
        }
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(
                h, new ArrayRealVector(new double[] {-4.0, -6.0, -10.0}), 0.0));
        final LinearEqualityConstraint equality = new LinearEqualityConstraint(
                coordinateRow(3, 0), new ArrayRealVector(1, 1.0));
        final LinearInequalityConstraint inequality = new LinearInequalityConstraint(
                coordinateRow(3, 1), new ArrayRealVector(1, 5.0));
        final LinearBoundedConstraint bounded = new LinearBoundedConstraint(
                coordinateRow(3, 2), new ArrayRealVector(1, 0.0), new ArrayRealVector(1, 2.0));
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        // Supply blocks in reverse output order, with the objective between them.
        final LagrangeSolution solution = solver.optimize(bounded, inequality, objective, equality);
        final RealVector projected = solver.getLastProjectedPoint();
        assertTrue(solver.isConverged());
        assertEquals(3, solution.getLambda().getDimension());
        assertEquals(3, projected.getDimension());
        final double[] point = {1.0, 5.0, 2.0};
        final double[] multipliers = {-2.0, 4.0, 6.0};
        for (int i = 0; i < point.length; ++i) {
            assertEquals(point[i], solution.getX().getEntry(i), 1e-9);
            assertEquals(point[i], projected.getEntry(i), 1e-9);
            assertEquals(multipliers[i], solution.getLambda().getEntry(i), 3e-9);
        }
    }

    /** Check bound dimensions against the objective without an initial guess. */
    @Test
    void testBoundDimensionsWithoutInitialGuess() {
        final CompressedSparseColumnMatrix p = new CompressedSparseColumnMatrix(2, 2);
        p.setEntry(0, 0, 2.0);
        p.setEntry(1, 1, 2.0);
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(
                p, new ArrayRealVector(new double[] {-2.0, -4.0}), 0.0));
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution solution = solver.optimize(objective,
                new SimpleBounds(new double[] {0.0, 0.0}, new double[] {3.0, 3.0}));
        assertTrue(solver.isConverged(), solver.getTerminationStatus().toString());
        assertEquals(1.0, solution.getX().getEntry(0), 1e-9);
        assertEquals(2.0, solution.getX().getEntry(1), 1e-9);

        for (final int dimension : new int[] {1, 3}) {
            final SparseADMMQPSolver invalid = new SparseADMMQPSolver();
            assertThrows(MathIllegalArgumentException.class, () ->
                    invalid.optimize(objective, new SimpleBounds(new double[dimension], new double[dimension])));
            assertEquals(0, invalid.getNumericFactors());
        }
    }

    /**
     * Solve an unconstrained, strictly convex QP.
     * @param refine whether to enable iterative refinement
     */
    private static void unconstrained(final boolean refine) {
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setRefineIteration(refine);
        final CompressedSparseColumnMatrix p = new CompressedSparseColumnMatrix(2, 2);
        p.setEntry(0, 0, 4.0);
        p.setEntry(0, 1, 1.0);
        p.setEntry(1, 0, 1.0);
        p.setEntry(1, 1, 2.0);
        final RealVector q = new ArrayRealVector(new double[] {-3.0, 1.0});
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(p, q, 7.0));
        final LagrangeSolution sol = solver.optimize(objective, options);
        checkUnconstrained(solver, sol);
        assertEquals(1.0, sol.getX().getEntry(0), 1e-9);
        assertEquals(-1.0, sol.getX().getEntry(1), 1e-9);
        assertEquals(5.0, sol.getValue(), 1e-9);
    }

    /**
     * Check the empty dual state and the single, reusable primal factorization.
     * @param solver optimizer after an unconstrained solve
     * @param sol returned solution
     */
    private static void checkUnconstrained(final SparseADMMQPSolver solver, final LagrangeSolution sol) {
        assertTrue(solver.isConverged(), solver.getTerminationStatus().toString());
        assertEquals(0, sol.getLambda().getDimension());
        assertEquals(0, solver.getLastProjectedPoint().getDimension());
        assertEquals(1, solver.getNumericFactors());
        assertEquals(0, solver.getPenaltyUpdates());
        assertEquals(0.0, solver.getPrimalResidual(), 0.0);
        assertTrue((solver.getDualResidual() < 1e-9), "Original stationarity tolerance was not satisfied");
    }

    /** Check a singular positive semidefinite Hessian and a flat objective. */
    @Test
    void testUnconstrainedSemidefinite() {
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final CompressedSparseColumnMatrix p = new CompressedSparseColumnMatrix(2, 2);
        p.setEntry(0, 0, 2.0);
        final RealVector q = new ArrayRealVector(new double[] {-4.0, 0.0});
        final LagrangeSolution sol = solver.optimize(new ObjectiveFunction(new QuadraticFunction(p, q, 3.0)),
                new InitialGuess(new double[] {0.0, 7.0}));
        checkUnconstrained(solver, sol);
        assertEquals(2.0, sol.getX().getEntry(0), 1e-9);
        assertEquals(7.0, sol.getX().getEntry(1), 1e-9);
        assertEquals(-1.0, sol.getValue(), 1e-9);
        final CompressedSparseColumnMatrix zero = new CompressedSparseColumnMatrix(2, 2);
        final LagrangeSolution flat = solver.optimize(new ObjectiveFunction(new QuadraticFunction(zero,
                new ArrayRealVector(2), 3.0)), new InitialGuess(new double[] {5.0, -2.0}));
        checkUnconstrained(solver, flat);
        assertEquals(5.0, flat.getX().getEntry(0), 1e-9);
        assertEquals(-2.0, flat.getX().getEntry(1), 1e-9);
        assertEquals(3.0, flat.getValue(), 1e-9);
    }

    /** Check that an unbounded linear objective is not reported as solved. */
    @Test
    void testUnconstrainedUnbounded() {
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final CompressedSparseColumnMatrix p = new CompressedSparseColumnMatrix(1, 1);
        final RealVector q = new ArrayRealVector(new double[] {-1.0});
        final LagrangeSolution sol = solver.optimize(new ObjectiveFunction(new QuadraticFunction(p, q, 0.0)),
                new MaxIter(3));
        assertFalse(solver.isConverged());
        assertEquals(SparseADMMQPSolver.TerminationStatus.MAX_ITERATIONS, solver.getTerminationStatus());
        assertEquals(3, solver.getIterations());
        assertEquals(0, sol.getLambda().getDimension());
        assertEquals(1, solver.getNumericFactors());
        assertEquals(0, solver.getPenaltyUpdates());
        assertEquals(1.0, solver.getDualResidual(), 0.0);
    }

    /** Verify the proximal path for positive definite and singular Hessians. */
    @Test
    void testUnconstrainedFactorCount() {
        for (final double diagonal : new double[] {2.0, 0.0}) {
            final SparseADMMQPSolver solver = new SparseADMMQPSolver();
            final CompressedSparseColumnMatrix h = new CompressedSparseColumnMatrix(2, 2);
            h.setEntry(0, 0, 2.0);
            h.setEntry(1, 1, diagonal);
            final LagrangeSolution solution = solver.optimize(new ObjectiveFunction(
                    new QuadraticFunction(h, new ArrayRealVector(new double[] {-4.0, -diagonal}), 0.0)));
            assertTrue(solver.isConverged());
            assertEquals(1, solver.getNumericFactors());
            assertEquals(0, solution.getLambda().getDimension());
            assertEquals(0, solver.getPenaltyUpdates());
            assertEquals(2.0, solution.getX().getEntry(0), 1.0e-9);
            assertEquals(diagonal == 0.0 ? 0.0 : 1.0, solution.getX().getEntry(1), 1.0e-9);
        }
    }

    @Test
    void testBoundedWithRefinement() {
        bounded(true);
    }

    @Test
    void testBoundedWithoutRefinement() {
        bounded(false);
    }

    @Test
    void testUnconstrainedWithRefinement() {
        unconstrained(true);
    }

    @Test
    void testUnconstrainedWithoutRefinement() {
        unconstrained(false);
    }

    @Test
    void testRestoreMultipliersAndProjectionsForFreeRows() {
        final CompressedSparseColumnMatrix h = new CompressedSparseColumnMatrix(1, 1);
        h.setEntry(0, 0, 2.0);
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(h,
                new ArrayRealVector(new double[] {-4.0}), 0.0));
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(3, 1);
        a.setEntry(0, 0, 3.0);
        a.setEntry(1, 0, 1.0);
        a.setEntry(2, 0, -2.0);
        final double inf = Double.POSITIVE_INFINITY;
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution bounded = solver.optimize(objective, new LinearBoundedConstraint(a,
                new ArrayRealVector(new double[] {-inf, 0.0, -inf}),
                new ArrayRealVector(new double[] {inf, 1.0, inf})));
        assertTrue(solver.isConverged());
        assertEquals(3, bounded.getLambda().getDimension());
        assertEquals(1.0, bounded.getX().getEntry(0), 1.0e-9);
        assertEquals(0.0, bounded.getLambda().getEntry(0), 0.0);
        assertEquals(2.0, bounded.getLambda().getEntry(1), 3.0e-9);
        assertEquals(0.0, bounded.getLambda().getEntry(2), 0.0);
        assertEquals(3.0 * bounded.getX().getEntry(0), solver.getLastProjectedPoint().getEntry(0), 0.0);
        assertEquals(1.0, solver.getLastProjectedPoint().getEntry(1), 0.0);
        assertEquals(-2.0 * bounded.getX().getEntry(0), solver.getLastProjectedPoint().getEntry(2), 0.0);
        final LagrangeSolution free = solver.optimize(objective, new LinearBoundedConstraint(a,
                new ArrayRealVector(3, -inf), new ArrayRealVector(3, inf)));
        assertTrue(solver.isConverged());
        assertEquals(1, solver.getNumericFactors());
        assertEquals(0, solver.getPenaltyUpdates());
        assertEquals(3, free.getLambda().getDimension());
        assertEquals(2.0, free.getX().getEntry(0), 1.0e-9);
        assertEquals(0.0, free.getLambda().getLInfNorm(), 0.0);
        assertEquals(0.0, solver.getLastProjectedPoint().subtract(a.operate(free.getX())).getLInfNorm(), 0.0);
    }

    /** A two-sided constraint stays one row, even if a separate variable bound is free. */
    @Test
    void testMixedFreeAndBoundedRows() {
        final CompressedSparseColumnMatrix h = CompressedSparseColumnMatrix.builder(2, 2)
                .add(0, 0, 2.0).add(1, 1, 2.0).build();
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(h,
                new ArrayRealVector(new double[] {-4.0, -6.0}), 0.0));
        final CompressedSparseColumnMatrix a = CompressedSparseColumnMatrix.builder(2, 2)
                .add(0, 0, 1.0).add(1, 0, 2.0).add(1, 1, -1.0).build();
        final double inf = Double.POSITIVE_INFINITY;
        final LinearBoundedConstraint constraints = new LinearBoundedConstraint(a,
                new ArrayRealVector(new double[] {0.0, -inf}), new ArrayRealVector(new double[] {1.0, inf}));
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution sol = solver.optimize(objective, constraints,
                new SimpleBounds(new double[] {-inf, -inf}, new double[] {inf, 1.5}));
        assertTrue(solver.isConverged());
        assertEquals(4, sol.getLambda().getDimension());
        assertEquals(2.0, sol.getLambda().getEntry(0), 3.0e-9);
        assertEquals(0.0, sol.getLambda().getEntry(1), 0.0);
        assertEquals(0.0, sol.getLambda().getEntry(2), 0.0);
        assertEquals(3.0, sol.getLambda().getEntry(3), 3.0e-9);
        assertEquals(0.5, solver.getLastProjectedPoint().getEntry(1), 3.0e-9);
        assertEquals(1.0, solver.getLastProjectedPoint().getEntry(2), 3.0e-9);
    }

    /** Equal coefficient rows can carry distinct bounds and multipliers. */
    @Test
    void testRepeatedInputRowsPreserveMultipliers() {
        final CompressedSparseColumnMatrix h = CompressedSparseColumnMatrix.builder(1, 1).add(0, 0, 2.0).build();
        final CompressedSparseColumnMatrix a = CompressedSparseColumnMatrix.builder(2, 1)
                .add(0, 0, 1.0).add(1, 0, 1.0).build();
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution sol = solver.optimize(
                new ObjectiveFunction(new QuadraticFunction(h, new ArrayRealVector(1, -4.0), 0.0)),
                new LinearBoundedConstraint(a, new ArrayRealVector(2), new ArrayRealVector(new double[] {1.0, 1.5})));
        assertTrue(solver.isConverged());
        assertEquals(1.0, sol.getX().getEntry(0), 1.0e-9);
        assertEquals(2, sol.getLambda().getDimension());
        assertEquals(2.0, sol.getLambda().getEntry(0), 3.0e-9);
        assertEquals(0.0, sol.getLambda().getEntry(1), 3.0e-9);
    }

    /** Use a diagonal objective, a dense constraint and read-only bounds. */
    @Test
    void testGenericInputs() {
        final RealMatrix h = new DiagonalMatrix(new double[] {2.0, 2.0});
        final RealVector q = new OpenMapRealVector(new double[] {-4.0, -6.0});
        final RealMatrix a = new Array2DRowRealMatrix(new double[][] {{1.0, 1.0}});
        final RealVector lower = RealVector.unmodifiableRealVector(new OpenMapRealVector(1));
        final RealVector upper = RealVector.unmodifiableRealVector(new ArrayRealVector(1, 3.0));
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution sol = solver.optimize(new ObjectiveFunction(new QuadraticFunction(h, q, 0.0)),
                new LinearBoundedConstraint(a, lower, upper));
        assertTrue(solver.isConverged());
        assertEquals(1.0, sol.getX().getEntry(0), 1.0e-9);
        assertEquals(2.0, sol.getX().getEntry(1), 1.0e-9);
        assertEquals(2.0, sol.getLambda().getEntry(0), 3.0e-9);
    }

    /** Preserve multiplier order when mixing matrix formats and omitting a free row. */
    @Test
    void testMixedMatrixFormats() {
        final RealMatrix h = new BlockRealMatrix(new double[][] {{2.0, 1.0}, {1.0, 2.0}});
        final RealVector q = new OpenMapRealVector(new double[] {-5.0, -4.0});
        final RealMatrix a = new OpenMapRealMatrix(2, 2);
        a.setEntry(0, 1, 2.0);
        a.setEntry(1, 0, 1.0);
        final double inf = Double.POSITIVE_INFINITY;
        final LinearBoundedConstraint bounds = new LinearBoundedConstraint(a,
                new ArrayRealVector(2, -inf), new OpenMapRealVector(new double[] {inf, 1.0}));
        final LinearInequalityConstraint lower = new LinearInequalityConstraint(
                coordinateRow(2, 1), new OpenMapRealVector(1));
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final LagrangeSolution sol = solver.optimize(new ObjectiveFunction(new QuadraticFunction(h, q, 0.0)),
                lower, bounds);
        assertTrue(solver.isConverged());
        assertEquals(1.0, sol.getX().getEntry(0), 1.0e-9);
        assertEquals(1.5, sol.getX().getEntry(1), 1.0e-9);
        assertEquals(0.0, sol.getLambda().getEntry(1), 0.0);
        assertEquals(1.5, sol.getLambda().getEntry(2), 3.0e-9);
        assertEquals(3.0, solver.getLastProjectedPoint().getEntry(1), 3.0e-9);
    }

    /** Copying or transposing the constraint matrix would fail this solve. */
    @Test
    void testBorrowedConstraintMatrix() {
        final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(1, 1) {
            @Override
            public CompressedSparseColumnMatrix copy() {
                throw new AssertionError("Unexpected coefficient copy");
            }

            @Override
            public CompressedSparseColumnMatrix transpose() {
                throw new AssertionError("Unexpected explicit transpose");
            }
        };
        a.setEntry(0, 0, 1.0);
        final CompressedSparseColumnMatrix h = CompressedSparseColumnMatrix.builder(1, 1).add(0, 0, 2.0).build();
        final ObjectiveFunction objective = new ObjectiveFunction(new QuadraticFunction(h,
                new ArrayRealVector(1, -4.0), 0.0));
        final SparseADMMQPSolver solver = new SparseADMMQPSolver();
        final SparseADMMQPOption options = new SparseADMMQPOption();
        options.setHotStart(true);
        final LinearBoundedConstraint bounded =
                new LinearBoundedConstraint(a, new ArrayRealVector(1), new ArrayRealVector(1, 1.0));
        solver.optimize(objective, bounded, options);
        assertTrue(solver.isConverged());
        solver.optimize(objective, bounded, options);
        assertTrue(solver.isConverged());
        assertEquals(1, solver.getIterations());
        a.setEntry(0, 0, 2.0);
        final LagrangeSolution changed = solver.optimize(objective, bounded, options);
        assertTrue(solver.isConverged());
        assertEquals(0.5, changed.getX().getEntry(0), 1.0e-9);
        final LinearInequalityConstraint lower = new LinearInequalityConstraint(a, new ArrayRealVector(1, 6.0));
        assertEquals(3.0, solver.optimize(objective, lower, options).getX().getEntry(0), 1.0e-9);
    }
}
