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

import java.util.Arrays;

import org.hipparchus.dfp.Dfp;
import org.hipparchus.dfp.DfpField;
import org.hipparchus.linear.CompressedSparseColumnMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.optim.nonlinear.vector.constrained.ADMMQPSolution;

/** Independent original-QP checks for polishing. */
final class PolishValidationData {

    /** Original unregularized quadratic program in signed ADMM multiplier convention. */
    record Problem(String name, CompressedSparseColumnMatrix h, CompressedSparseColumnMatrix a,
                   RealVector q, RealVector lower, RealVector upper, double constant,
                   double referenceObjective, double objectiveTolerance) { }

    /** Independent original-QP metrics in the input coordinates. */
    record Metrics(double primal, double dual, double feasibility, double natural,
                   double complementarity, double multiplierSign, double primalTolerance,
                   double dualTolerance, double objective, double objectiveError, boolean finite) {
        boolean certified() {
            return finite && primal <= primalTolerance && dual <= dualTolerance &&
                    feasibility <= primalTolerance && natural <= primalTolerance;
        }

    }

    /** Compare double-vector contents without a tolerance. */
    static boolean sameBits(final RealVector a, final RealVector b) {
        if (a.getDimension() != b.getDimension()) { return false; }
        for (int i = 0; i < a.getDimension(); ++i) {
            if (Double.doubleToRawLongBits(a.getEntry(i)) != Double.doubleToRawLongBits(b.getEntry(i))) {
                return false;
            }
        }
        return true;
    }

    /** Convert the provided finite double vector to extended precision. */
    private static Dfp[] extended(final DfpField field, final RealVector vector) {
        final Dfp[] result = new Dfp[vector.getDimension()];
        for (int i = 0; i < result.length; ++i) { result[i] = field.newDfp(vector.getEntry(i)); }
        return result;
    }

    /** Compute a sparse product in extended precision on the original coefficients. */
    private static Dfp[] multiply(final DfpField field, final CompressedSparseColumnMatrix matrix,
                                  final Dfp[] x, final boolean transpose) {
        final int n = matrix.getColumnDimension();
        final Dfp[] result = new Dfp[transpose ? n : matrix.getRowDimension()];
        Arrays.fill(result, field.getZero());
        matrix.forEachStoredEntry((row, column, value) -> {
            final int target = transpose ? column : row;
            final int source = transpose ? row : column;
            result[target] = result[target].add(field.newDfp(value).multiply(x[source]));
        });
        return result;
    }

    /** Infinity norm of a vector evaluated in extended precision. */
    private static double norm(final Dfp[] vector) {
        double result = 0.0;
        for (final Dfp value : vector) { result = Math.max(result, value.abs().toDouble()); }
        return result;
    }

    /** Project onto the finite endpoints of an interval. */
    private static Dfp project(final DfpField field, final Dfp value, final double lower, final double upper) {
        Dfp result = value;
        if (Double.isFinite(lower)) {
            final Dfp bound = field.newDfp(lower);
            if (result.lessThan(bound)) { result = bound; }
        }
        if (Double.isFinite(upper)) {
            final Dfp bound = field.newDfp(upper);
            if (result.greaterThan(bound)) { result = bound; }
        }
        return result;
    }

    /** Evaluate original KKT residuals and the objective in DfpField(40). */
    static Metrics measure(final Problem problem, final ADMMQPSolution state,
                           final double epsAbs, final double epsRel) {
        final DfpField field = new DfpField(40);
        final Dfp[] x = extended(field, state.getX());
        final Dfp[] y = extended(field, state.getLambda());
        final Dfp[] z = extended(field, state.getZ());
        final Dfp[] ax = multiply(field, problem.a(), x, false);
        final Dfp[] hx = multiply(field, problem.h(), x, false);
        final Dfp[] aty = multiply(field, problem.a(), y, true);
        final double pt = epsAbs + epsRel * Math.max(norm(ax), norm(z));
        final double dt = epsAbs + epsRel * Math.max(norm(hx), Math.max(problem.q().getLInfNorm(), norm(aty)));
        double rp = 0.0;
        double rd = 0.0;
        double feasibility = 0.0;
        double natural = 0.0;
        double complementarity = 0.0;
        double sign = 0.0;
        for (int i = 0; i < ax.length; ++i) {
            final double lower = problem.lower().getEntry(i);
            final double upper = problem.upper().getEntry(i);
            rp = Math.max(rp, ax[i].subtract(z[i]).abs().toDouble());
            if (Double.isFinite(lower)) { feasibility = Math.max(feasibility, field.newDfp(lower).subtract(ax[i]).toDouble()); }
            if (Double.isFinite(upper)) { feasibility = Math.max(feasibility, ax[i].subtract(field.newDfp(upper)).toDouble()); }
            natural = Math.max(natural, ax[i].subtract(project(field, ax[i].add(y[i]), lower, upper)).abs().toDouble());
            final double yi = state.getLambda().getEntry(i);
            if (lower != upper && yi != 0.0) {
                final double bound = yi > 0.0 ? upper : lower;
                if (Double.isFinite(bound)) {
                    complementarity = Math.max(complementarity,
                            y[i].multiply(ax[i].subtract(field.newDfp(bound))).abs().toDouble());
                } else {
                    sign = Math.max(sign, Math.abs(yi));
                }
            }
        }
        Dfp objective = field.newDfp(problem.constant());
        for (int j = 0; j < x.length; ++j) {
            rd = Math.max(rd, hx[j].add(field.newDfp(problem.q().getEntry(j))).add(aty[j]).abs().toDouble());
            objective = objective.add(x[j].multiply(hx[j]).multiply(field.newDfp(0.5)))
                    .add(x[j].multiply(field.newDfp(problem.q().getEntry(j))));
        }
        final double value = objective.toDouble();
        final double error = objective.subtract(field.newDfp(problem.referenceObjective())).abs()
                .divide(field.newDfp(1.0 + Math.abs(problem.referenceObjective()))).toDouble();
        final boolean finite = Double.isFinite(rp) && Double.isFinite(rd) && Double.isFinite(feasibility) &&
                Double.isFinite(natural) && Double.isFinite(complementarity) && Double.isFinite(sign) &&
                Double.isFinite(pt) && Double.isFinite(dt) && Double.isFinite(value) && Double.isFinite(error);
        return new Metrics(rp, rd, feasibility, natural, complementarity, sign, pt, dt, value, error, finite);
    }
}
