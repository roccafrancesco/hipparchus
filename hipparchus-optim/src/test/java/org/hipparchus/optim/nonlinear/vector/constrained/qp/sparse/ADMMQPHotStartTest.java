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

import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.optim.MaxIter;
import org.hipparchus.optim.nonlinear.scalar.ObjectiveFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.LagrangeSolution;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearBoundedConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.QuadraticFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPOption;
import org.hipparchus.optim.nonlinear.vector.constrained.SparseADMMQPSolver;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Regression checks for hot starts on sequences of scalar quadratic programs. */
class ADMMQPHotStartTest {

    /** Solver shared by successive problems in one sequence. */
    private final SparseADMMQPSolver solver = new SparseADMMQPSolver();

    /** Options for this sequence. */
    private final SparseADMMQPOption options = new SparseADMMQPOption();

    /** Constraint matrix. */
    private final CompressedSparseColumnMatrix a = new CompressedSparseColumnMatrix(1, 1);

    /** Objective with unconstrained minimum at x = 2. */
    private final QuadraticFunction objective;

    /** Prepare the problem x² − 4x subject to 0 ≤ x ≤ 1. */
    ADMMQPHotStartTest() {
        options.setPolishing(false);
        final CompressedSparseColumnMatrix h = new CompressedSparseColumnMatrix(1, 1);
        h.setEntry(0, 0, 2.0);
        objective = new QuadraticFunction(h, new ArrayRealVector(1, -4.0), 0.0);
        a.setEntry(0, 0, 1.0);
    }

    /** Solve with the specified upper bound and check the start mode.
     * @param upper upper bound on the linear constraint
     * @param reuse expected factorization reuse
     * @return solution
     */
    private LagrangeSolution solve(final double upper, final boolean reuse) {
        final LagrangeSolution result = solver.optimize(new ObjectiveFunction(objective),
                new LinearBoundedConstraint(a, new ArrayRealVector(1), new ArrayRealVector(1, upper)),
                new MaxIter(SparseADMMQPSolver.DEFAULT_MAX_ITERATIONS), options);
        assertTrue(solver.isConverged());
        assertEquals(reuse, solver.isFactorizationReused());
        assertEquals(0, solver.getColdRestarts());
        return result;
    }

    /** Verify opt-in, cache ownership and changes to the linear term and bounds. */
    @Test
    void testReuseAfterChangingLinearTermAndBounds() {
        assertFalse(options.isHotStart(), "Hot start enabled by default");
        solve(1.0, false);
        options.setHotStart(true);
        final LagrangeSolution first = solve(1.0, false);
        first.getX().setEntry(0, Double.NaN);
        first.getLambda().setEntry(0, Double.NaN);
        solver.getLastProjectedPoint().setEntry(0, Double.NaN);
        solve(1.0, true);
        assertEquals(1, solver.getIterations());
        assertEquals(0, solver.getNumericFactors());
        objective.getQ().setEntry(0, -3.0);
        final LagrangeSolution updated = solve(0.75, true);
        assertEquals(0.75, updated.getX().getEntry(0), 1.0e-9);
        assertEquals(1.5, updated.getLambda().getEntry(0), 3.0e-9);
        options.setHotStart(false);
        solve(1.0, false);
        options.setHotStart(true);
        solve(1.0, false);
    }

    /** Check numerical changes to the same CSC matrix instances and to sigma. */
    @Test
    void testRefactorAfterChangingMatricesOrSigma() {
        options.setHotStart(true);
        solve(1.0, false);
        objective.getP().setEntry(0, 0, 3.0);
        solve(1.0, false);
        a.setEntry(0, 0, 2.0);
        solve(1.0, false);
        options.setSigma(1.0e-5);
        solve(1.0, false);
        solve(1.0, true);
    }

    /** Changes to the initial penalty invalidate factors, changes to refinement do not. */
    @Test
    void testPenaltyAndRefinementOnHotStart() {
        options.setHotStart(true);
        solve(1.0, false);
        options.setRefineIteration(false);
        solve(1.0, true);
        assertEquals(0, solver.getLinearCorrections());
        options.setRho(1.0);
        solve(1.0, false);
        options.setRefineMax(1);
        options.setRefineIteration(true);
        solve(1.0, true);
        assertTrue(solver.getLinearCorrections() <= solver.getIterations());
    }

    /** Swap two identical rows so the reduced matrix stays unchanged while the free row moves. */
    @Test
    void testInvalidateCacheWhenFreeRowsMove() {
        options.setHotStart(true);
        final CompressedSparseColumnMatrix rows = new CompressedSparseColumnMatrix(2, 1);
        rows.setEntry(0, 0, 1.0);
        rows.setEntry(1, 0, 1.0);
        for (int i = 0; i < 2; ++i) {
            final ArrayRealVector lower = new ArrayRealVector(2, Double.NEGATIVE_INFINITY);
            final ArrayRealVector upper = new ArrayRealVector(2, Double.POSITIVE_INFINITY);
            upper.setEntry(i, 1.0);
            final LagrangeSolution sol = solver.optimize(new ObjectiveFunction(objective),
                    new LinearBoundedConstraint(rows, lower, upper), options);
            assertTrue(solver.isConverged());
            assertFalse(solver.isFactorizationReused());
            assertEquals(0.0, sol.getLambda().getEntry(1 - i));
            assertEquals(2.0, sol.getLambda().getEntry(i), 3.0e-9);
        }
    }

    /** A solve that exhausts its iteration budget must leave no reusable state. */
    @Test
    void testDiscardStateAtIterationLimit() {
        options.setHotStart(true);
        solve(1.0, false);
        objective.getQ().setEntry(0, 4.0);
        solver.optimize(new ObjectiveFunction(objective),
                new LinearBoundedConstraint(a, new ArrayRealVector(1), new ArrayRealVector(1, 1.0)),
                new MaxIter(1), options);
        assertTrue(solver.isFactorizationReused());
        assertEquals(1, solver.getIterations());
        assertEquals(SparseADMMQPSolver.TerminationStatus.MAX_ITERATIONS, solver.getTerminationStatus());
        solve(1.0, false);
    }

    /** Exercise one cold restart and disposal of a failed hot start. */
    @Test
    void testColdRestartSharesIterationBudget() {
        options.setHotStart(true);
        options.setEpsRel(1.0e-12);
        objective.getP().setEntry(0, 0, 3.0e8);
        objective.getQ().setEntry(0, 0.0);
        solve(0.0, false);
        final ArrayRealVector rhs = new ArrayRealVector(1, 1.0);
        final LinearBoundedConstraint equality = new LinearBoundedConstraint(a, rhs, rhs);
        for (int i = 0; i < 2; ++i) {
            solver.optimize(new ObjectiveFunction(objective), equality,
                                 new MaxIter(SparseADMMQPSolver.DEFAULT_MAX_ITERATIONS), options);
            assertEquals(SparseADMMQPSolver.TerminationStatus.PENALTY_LIMIT, solver.getTerminationStatus());
            assertEquals((i == 0 ? 1 : 0), solver.getColdRestarts());
            assertEquals((i == 0), solver.isFactorizationReused());
        }
        // Leave exactly one iteration for the cold restart.
        final int budget = solver.getIterations() + 1;
        solve(0.0, false);
        solver.optimize(new ObjectiveFunction(objective), equality, new MaxIter(budget), options);
        assertEquals(SparseADMMQPSolver.TerminationStatus.MAX_ITERATIONS, solver.getTerminationStatus());
        assertEquals(1, solver.getColdRestarts());
        assertEquals(budget, solver.getIterations());
    }
}
