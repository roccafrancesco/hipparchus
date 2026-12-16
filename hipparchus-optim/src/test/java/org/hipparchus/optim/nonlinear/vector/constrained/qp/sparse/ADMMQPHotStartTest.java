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
        options.setPolish(false);
        final CompressedSparseColumnMatrix h = new CompressedSparseColumnMatrix(1, 1);
        h.setEntry(0, 0, 2.0);
        objective = new QuadraticFunction(h, new ArrayRealVector(1, -4.0), 0.0);
        a.setEntry(0, 0, 1.0);
    }

    /** Solve with the specified upper bound and iteration limit.
     * @param upper upper bound on the linear constraint
     * @param maxIter iteration limit
     * @return solution
     */
    private LagrangeSolution solve(final double upper, final int maxIter) {
        return solver.optimize(new ObjectiveFunction(objective),
                new LinearBoundedConstraint(a, new ArrayRealVector(1), new ArrayRealVector(1, upper)),
                new MaxIter(maxIter), options);
    }

    /** A solved point and its multipliers must be independent of caller edits. */
    @Test
    void testHotStartOwnership() {
        assertFalse(options.isHotStart());
        options.setHotStart(true);
        final LagrangeSolution first = solve(1.0, 50000);
        assertTrue(solver.isConverged());
        first.getX().setEntry(0, Double.NaN);
        first.getLambda().setEntry(0, Double.NaN);
        solver.getLastProjectedPoint().setEntry(0, Double.NaN);
        final LagrangeSolution repeated = solve(1.0, 1);
        assertTrue(solver.isConverged());
        assertEquals(1, solver.getIterations());
        assertEquals(1, solver.getNumericFactors());
        assertEquals(1.0, repeated.getX().getEntry(0), 1.0e-9);
        assertEquals(2.0, repeated.getLambda().getEntry(0), 3.0e-9);
    }

    /** Check both previous vectors in the first step of a different KKT system. */
    @Test
    void testFirstStepWithChangedCoefficients() {
        options.setHotStart(true);
        final LagrangeSolution old = solve(1.0, 50000);
        assertTrue(solver.isConverged());
        objective.getP().setEntry(0, 0, 3.0);
        a.setEntry(0, 0, 2.0);
        options.setSigma(1.0);
        options.setRho(1.0);
        final LagrangeSolution next = solve(1.5, 1);
        // The new upper bound clips 2 x + y to 1.5. Eliminate the auxiliary KKT variable.
        final double expected = (old.getX().getEntry(0) + 4.0 + 2.0 * (1.5 - old.getLambda().getEntry(0))) / 8.0;
        assertEquals(expected, next.getX().getEntry(0), 1.0e-14);
        assertEquals(1, solver.getNumericFactors());
    }

    /** Disabling hot starts discards the previous point even after a successful solve. */
    @Test
    void testDisabledHotStart() {
        options.setHotStart(true);
        solve(1.0, 50000);
        options.setHotStart(false);
        solve(1.0, 50000);
        assertTrue(solver.getIterations() > 1);
        options.setHotStart(true);
        solve(1.0, 1);
        assertFalse(solver.isConverged());
    }

    /** A newly constrained row starts with its own former zero multiplier. */
    @Test
    void testMovingFreeRow() {
        options.setHotStart(true);
        final CompressedSparseColumnMatrix rows = CompressedSparseColumnMatrix.builder(2, 1)
                .add(0, 0, 1.0).add(1, 0, 1.0).build();
        final ArrayRealVector lower = new ArrayRealVector(2, Double.NEGATIVE_INFINITY);
        final ArrayRealVector upper = new ArrayRealVector(new double[] {1.0, Double.POSITIVE_INFINITY});
        final LagrangeSolution old = solver.optimize(new ObjectiveFunction(objective),
                new LinearBoundedConstraint(rows, lower, upper), options);
        assertTrue(solver.isConverged());
        assertEquals(0.0, old.getLambda().getEntry(1));
        options.setRho(1.0);
        options.setSigma(1.0);
        final ArrayRealVector moved = new ArrayRealVector(new double[] {Double.POSITIVE_INFINITY, 1.0});
        final LagrangeSolution next = solver.optimize(new ObjectiveFunction(objective),
                new LinearBoundedConstraint(rows, lower, moved), new MaxIter(1), options);
        final double x = old.getX().getEntry(0);
        assertEquals((x + 4.0 + Math.min(x, 1.0)) / 4.0, next.getX().getEntry(0), 1.0e-14);
        assertEquals(0.0, next.getLambda().getEntry(0));
    }

    /** A failed solve cannot supply the next starting point. */
    @Test
    void testDiscardStateAtIterationLimit() {
        options.setHotStart(true);
        solve(1.0, 50000);
        solve(0.25, 1);
        assertEquals(SparseADMMQPSolver.TerminationStatus.MAX_ITERATIONS, solver.getTerminationStatus());
        final LagrangeSolution next = solve(1.0, 1);
        assertEquals(4.0 / (2.0 + options.getSigma() + options.getRho()), next.getX().getEntry(0), 1.0e-14);
    }

    /** A different number of rows requires a fresh initial point. */
    @Test
    void testChangedDimension() {
        options.setHotStart(true);
        solve(1.0, 50000);
        final CompressedSparseColumnMatrix rows = CompressedSparseColumnMatrix.builder(2, 1)
                .add(0, 0, 1.0).add(1, 0, 1.0).build();
        final LagrangeSolution next = solver.optimize(new ObjectiveFunction(objective),
                new LinearBoundedConstraint(rows, new ArrayRealVector(2), new ArrayRealVector(2, 1.0)),
                new MaxIter(1), options);
        assertEquals(4.0 / (2.0 + options.getSigma() + 2 * options.getRho()), next.getX().getEntry(0), 1.0e-14);
    }
}
