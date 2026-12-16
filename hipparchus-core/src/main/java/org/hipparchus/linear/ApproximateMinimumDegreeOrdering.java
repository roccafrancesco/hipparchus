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
/*
 * Derived from AMD 2.4.6, distributed with OSQP 1.0.0.
 * The original license and copyright notice follow.
 * AMD, Copyright (c), 1996-2015, Timothy A. Davis,
 * Patrick R. Amestoy, and Iain S. Duff.  All Rights Reserved.
 *
 * Availability:
 *
 *     http://www.suitesparse.com
 *
 * -------------------------------------------------------------------------------
 * AMD License: BSD 3-clause:
 * -------------------------------------------------------------------------------
 *
 *     Redistribution and use in source and binary forms, with or without
 *     modification, are permitted provided that the following conditions are met:
 *         * Redistributions of source code must retain the above copyright
 *           notice, this list of conditions and the following disclaimer.
 *         * Redistributions in binary form must reproduce the above copyright
 *           notice, this list of conditions and the following disclaimer in the
 *           documentation and/or other materials provided with the distribution.
 *         * Neither the name of the organizations to which the authors are
 *           affiliated, nor the names of its contributors may be used to endorse
 *           or promote products derived from this software without specific prior
 *           written permission.
 *
 *     THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *     AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *     IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *     ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
 *     DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 *     (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *     LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 *     ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 *     (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 *     SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

package org.hipparchus.linear;

import java.util.Arrays;
import org.hipparchus.exception.LocalizedCoreFormats;
import org.hipparchus.exception.MathIllegalArgumentException;
import org.hipparchus.util.FastMath;

/**
 * Approximate minimum degree ordering of symmetric sparsity patterns.
 * <p>Uses AMD 2.4.6; see Amestoy, Davis and Duff,
 * SIAM J. Matrix Anal. Appl. 17(4), 886-905 (1996).
 * Input values are ignored. The permutation maps new indices to original indices.</p>
 * @since 5.1
 */
public final class ApproximateMinimumDegreeOrdering {
    /** Absent list entry. */
    private static final int EMPTY = -1;
    /** Dense-node threshold coefficient, as in AMD. */
    private static final double DENSE = 10.0;

    /** Utility class. */
    private ApproximateMinimumDegreeOrdering() { }

    /**
     * Order a square CSC matrix containing its structural upper triangle.
     * Structural zeros are treated as edges. The diagonal is ignored.
     * @param upper upper triangular CSC structure (sorted, distinct rows)
     * @return permutation, new index to original index
     */
    public static int[] order(final CompressedSparseColumnMatrix upper) {
        final int n = upper.getColumnDimension();
        if (upper.getRowDimension() != n) {
            throw invalid("AMD requires a square matrix");
        }
        if (n == 0) {
            return new int[0];
        }
        final int[] ap = upper.getColumnPointers();
        final int[] ai = upper.getRowIndices();
        final int[] len = new int[n];
        long edges = 0;
        // Expand the upper triangle into the symmetric graph.
        for (int j = 0; j < n; ++j) {
            for (int p = ap[j]; p < ap[j + 1]; ++p) {
                final int i = ai[p];
                if (i > j) {
                    throw invalid("AMD requires the structural upper triangle");
                }
                if (i != j) {
                    ++len[i];
                    ++len[j];
                    edges += 2;
                }
            }
        }
        final long capacity = edges + edges / 5 + n;
        if (capacity > Integer.MAX_VALUE - 8L) {
            throw invalid("AMD workspace exceeds Java array capacity");
        }
        final int[] pe = new int[n];
        int pfree = 0;
        for (int j = 0; j < n; ++j) {
            pe[j] = pfree;
            pfree += len[j];
        }
        final int[] iw = new int[(int) capacity];
        final int[] next = pe.clone();
        for (int j = 0; j < n; ++j) {
            for (int p = ap[j]; p < ap[j + 1]; ++p) {
                final int i = ai[p];
                if (i != j) {
                    iw[next[i]++] = j;
                    iw[next[j]++] = i;
                }
            }
        }
        return eliminate(n, pe, iw, len, pfree);
    }

    /** Encode or decode a parent or a hash-list link. */
    private static int flip(final int i) {
        return -i - 2;
    }

    /** Reset marker epochs before overflow. */
    private static int clearFlag(final long flag, final int limit, final int[] w) {
        if (flag < 2 || flag >= limit) {
            for (int i = 0; i < w.length; ++i) {
                if (w[i] != 0) {
                    w[i] = 1;
                }
            }
            return 2;
        }
        return (int) flag;
    }

    /** Remove a principal variable from its degree bucket. */
    private static void unlink(final int i, final int[] next, final int[] last,
                               final int[] head, final int[] degree) {
        final int after = next[i];
        final int before = last[i];
        if (after != EMPTY) {
            last[after] = before;
        }
        if (before != EMPTY) {
            next[before] = after;
        } else {
            head[degree[i]] = after;
        }
    }

    /** Quotient-graph elimination with the default AMD aggressive absorption. */
    private static int[] eliminate(final int n, final int[] pe, final int[] iw,
                                   final int[] len, int pfree) {
        final int[] nv = new int[n];
        final int[] next = new int[n];
        final int[] last = new int[n];
        final int[] head = new int[n];
        final int[] elen = new int[n];
        final int[] degree = len.clone();
        final int[] w = new int[n];
        Arrays.fill(nv, 1);
        Arrays.fill(w, 1);
        Arrays.fill(next, EMPTY);
        Arrays.fill(last, EMPTY);
        Arrays.fill(head, EMPTY);
        final int dense = FastMath.min(n, FastMath.max(16, (int) (DENSE * FastMath.sqrt(n))));
        final int wbig = Integer.MAX_VALUE - n;
        int wflg = 2;
        int nel = 0;
        int mindeg = 0;
        int lemax = 0;
        for (int i = 0; i < n; ++i) {
            final int deg = degree[i];
            if (deg == 0) {
                elen[i] = flip(1);
                ++nel;
                pe[i] = EMPTY;
                w[i] = 0;
            } else if (deg > dense) {
                // Dense vertices are postponed until after sparse elimination.
                nv[i] = 0;
                elen[i] = EMPTY;
                ++nel;
                pe[i] = EMPTY;
            } else {
                final int after = head[deg];
                if (after != EMPTY) {
                    last[after] = i;
                }
                next[i] = after;
                head[deg] = i;
            }
        }
        while (nel < n) {
            // Select a principal variable of minimum approximate external degree.
            int me = EMPTY;
            int deg;
            for (deg = mindeg; deg < n; ++deg) {
                me = head[deg];
                if (me != EMPTY) {
                    break;
                }
            }
            if (me == EMPTY) {
                throw invalid("Invalid AMD degree lists");
            }
            mindeg = deg;
            final int after = next[me];
            if (after != EMPTY) {
                last[after] = EMPTY;
            }
            head[deg] = after;
            final int elenme = elen[me];
            int nvpiv = nv[me];
            nel += nvpiv;
            nv[me] = -nvpiv;
            int degme = 0;
            int pme1;
            int pme2;
            // Assemble the new element as the union of adjacent elements and
            // adjacent principal variables. Negative Nv marks this union.
            if (elenme == 0) {
                pme1 = pe[me];
                pme2 = pme1 - 1;
                for (int p = pme1; p < pme1 + len[me]; ++p) {
                    final int i = iw[p];
                    final int nvi = nv[i];
                    if (nvi > 0) {
                        degme += nvi;
                        nv[i] = -nvi;
                        iw[++pme2] = i;
                        unlink(i, next, last, head, degree);
                    }
                }
            } else {
                int p = pe[me];
                pme1 = pfree;
                final int slenme = len[me] - elenme;
                for (int knt1 = 1; knt1 <= elenme + 1; ++knt1) {
                    final int e;
                    int pj;
                    final int ln;
                    if (knt1 > elenme) {
                        e = me;
                        pj = p;
                        ln = slenme;
                    } else {
                        e = iw[p++];
                        pj = pe[e];
                        ln = len[e];
                    }
                    for (int knt2 = 1; knt2 <= ln; ++knt2) {
                        final int i = iw[pj++];
                        final int nvi = nv[i];
                        if (nvi > 0) {
                            if (pfree >= iw.length) {
                                // Compact the shared quotient-graph workspace,
                                // preserving the unprocessed tails and new element.
                                pe[me] = p;
                                len[me] -= knt1;
                                if (len[me] == 0) {
                                    pe[me] = EMPTY;
                                }
                                pe[e] = pj;
                                len[e] = ln - knt2;
                                if (len[e] == 0) {
                                    pe[e] = EMPTY;
                                }
                                for (int j = 0; j < n; ++j) {
                                    final int pn = pe[j];
                                    if (pn >= 0) {
                                        pe[j] = iw[pn];
                                        iw[pn] = flip(j);
                                    }
                                }
                                int src = 0;
                                int dst = 0;
                                while (src < pme1) {
                                    final int j = flip(iw[src++]);
                                    if (j >= 0) {
                                        iw[dst] = pe[j];
                                        pe[j] = dst++;
                                        final int lenj = len[j];
                                        for (int k = 1; k < lenj; ++k) {
                                            iw[dst++] = iw[src++];
                                        }
                                    }
                                }
                                final int start = dst;
                                for (src = pme1; src < pfree; ++src) {
                                    iw[dst++] = iw[src];
                                }
                                pme1 = start;
                                pfree = dst;
                                pj = pe[e];
                                p = pe[me];
                            }
                            degme += nvi;
                            nv[i] = -nvi;
                            iw[pfree++] = i;
                            unlink(i, next, last, head, degree);
                        }
                    }
                    if (e != me) {
                        pe[e] = flip(me);
                        w[e] = 0;
                    }
                }
                pme2 = pfree - 1;
            }
            degree[me] = degme;
            pe[me] = pme1;
            len[me] = pme2 - pme1 + 1;
            elen[me] = flip(nvpiv + degme);
            wflg = clearFlag(wflg, wbig, w);
            // First scan: determine each surviving element's external size.
            for (int pme = pme1; pme <= pme2; ++pme) {
                final int i = iw[pme];
                final int eln = elen[i];
                if (eln > 0) {
                    final int nvi = -nv[i];
                    final int wnvi = wflg - nvi;
                    for (int p = pe[i]; p < pe[i] + eln; ++p) {
                        final int e = iw[p];
                        int we = w[e];
                        if (we >= wflg) {
                            we -= nvi;
                        } else if (we != 0) {
                            we = degree[e] + wnvi;
                        }
                        w[e] = we;
                    }
                }
            }
            // Second scan: update external degrees and absorb empty elements.
            for (int pme = pme1; pme <= pme2; ++pme) {
                final int i = iw[pme];
                final int p1 = pe[i];
                final int p2 = p1 + elen[i] - 1;
                int pn = p1;
                long hash = 0;
                deg = 0;
                for (int p = p1; p <= p2; ++p) {
                    final int e = iw[p];
                    final int we = w[e];
                    if (we != 0) {
                        final int dext = we - wflg;
                        if (dext > 0) {
                            deg += dext;
                            iw[pn++] = e;
                            hash += e;
                        } else {
                            pe[e] = flip(me);
                            w[e] = 0;
                        }
                    }
                }
                elen[i] = pn - p1 + 1;
                final int p3 = pn;
                final int p4 = p1 + len[i];
                for (int p = p2 + 1; p < p4; ++p) {
                    final int j = iw[p];
                    if (nv[j] > 0) {
                        deg += nv[j];
                        iw[pn++] = j;
                        hash += j;
                    }
                }
                if (elen[i] == 1 && p3 == pn) {
                    // Mass elimination of a variable with no external neighbors.
                    pe[i] = flip(me);
                    final int nvi = -nv[i];
                    degme -= nvi;
                    nvpiv += nvi;
                    nel += nvi;
                    nv[i] = 0;
                    elen[i] = EMPTY;
                } else {
                    degree[i] = FastMath.min(degree[i], deg);
                    iw[pn] = iw[p3];
                    iw[p3] = iw[p1];
                    iw[p1] = me;
                    len[i] = pn - p1 + 1;
                    final int h = (int) (hash % n);
                    final int j = head[h];
                    if (j <= EMPTY) {
                        next[i] = flip(j);
                        head[h] = flip(i);
                    } else {
                        next[i] = last[j];
                        last[j] = i;
                    }
                    last[i] = h;
                }
            }
            degree[me] = degme;
            lemax = FastMath.max(lemax, degme);
            wflg = clearFlag((long) wflg + lemax, wbig, w);
            // Hash identical adjacency sets, merging equivalent supervariables.
            for (int pme = pme1; pme <= pme2; ++pme) {
                int i = iw[pme];
                if (nv[i] < 0) {
                    final int hash = last[i];
                    int j = head[hash];
                    if (j == EMPTY) {
                        i = EMPTY;
                    } else if (j < EMPTY) {
                        i = flip(j);
                        head[hash] = EMPTY;
                    } else {
                        i = last[j];
                        last[j] = EMPTY;
                    }
                    while (i != EMPTY && next[i] != EMPTY) {
                        final int ln = len[i];
                        final int eln = elen[i];
                        for (int p = pe[i] + 1; p < pe[i] + ln; ++p) {
                            w[iw[p]] = wflg;
                        }
                        int jlast = i;
                        j = next[i];
                        while (j != EMPTY) {
                            boolean same = len[j] == ln && elen[j] == eln;
                            for (int p = pe[j] + 1; same && p < pe[j] + ln; ++p) {
                                same = w[iw[p]] == wflg;
                            }
                            if (same) {
                                pe[j] = flip(i);
                                nv[i] += nv[j];
                                nv[j] = 0;
                                elen[j] = EMPTY;
                                j = next[j];
                                next[jlast] = j;
                            } else {
                                jlast = j;
                                j = next[j];
                            }
                        }
                        ++wflg;
                        i = next[i];
                    }
                }
            }
            // Restore surviving variables to degree buckets.
            int p = pme1;
            final int nleft = n - nel;
            for (int pme = pme1; pme <= pme2; ++pme) {
                final int i = iw[pme];
                final int nvi = -nv[i];
                if (nvi > 0) {
                    nv[i] = nvi;
                    deg = FastMath.min(degree[i] + degme - nvi, nleft - nvi);
                    final int inext = head[deg];
                    if (inext != EMPTY) {
                        last[inext] = i;
                    }
                    next[i] = inext;
                    last[i] = EMPTY;
                    head[deg] = i;
                    mindeg = FastMath.min(mindeg, deg);
                    degree[i] = deg;
                    iw[p++] = i;
                }
            }
            nv[me] = nvpiv;
            len[me] = p - pme1;
            if (len[me] == 0) {
                pe[me] = EMPTY;
                w[me] = 0;
            }
            if (elenme != 0) {
                pfree = p;
            }
        }
        // Decode the assembly tree and compress absorbed-variable parent paths.
        for (int i = 0; i < n; ++i) {
            pe[i] = flip(pe[i]);
            elen[i] = flip(elen[i]);
        }
        for (int i = 0; i < n; ++i) {
            if (nv[i] == 0 && pe[i] != EMPTY) {
                int j = pe[i];
                while (nv[j] == 0) {
                    j = pe[j];
                }
                final int e = j;
                j = i;
                while (nv[j] == 0) {
                    final int jnext = pe[j];
                    pe[j] = e;
                    j = jnext;
                }
            }
        }
        postorder(pe, nv, elen, w, head, next, last);
        Arrays.fill(head, EMPTY);
        Arrays.fill(next, EMPTY);
        for (int e = 0; e < n; ++e) {
            if (w[e] != EMPTY) {
                head[w[e]] = e;
            }
        }
        nel = 0;
        for (int k = 0; k < n && head[k] != EMPTY; ++k) {
            final int e = head[k];
            next[e] = nel;
            nel += nv[e];
        }
        for (int i = 0; i < n; ++i) {
            if (nv[i] == 0) {
                final int e = pe[i];
                if (e != EMPTY) {
                    next[i] = next[e]++;
                } else {
                    next[i] = nel++;
                }
            }
        }
        // The inverse of the elimination-number array is the requested order.
        for (int i = 0; i < n; ++i) {
            last[next[i]] = i;
        }
        return last;
    }

    /** Postorder the assembly tree, visiting its largest child last. */
    private static void postorder(final int[] parent, final int[] nv, final int[] size,
                                  final int[] order, final int[] child,
                                  final int[] sibling, final int[] stack) {
        final int n = parent.length;
        Arrays.fill(child, EMPTY);
        Arrays.fill(sibling, EMPTY);
        for (int j = n - 1; j >= 0; --j) {
            if (nv[j] > 0 && parent[j] != EMPTY) {
                sibling[j] = child[parent[j]];
                child[parent[j]] = j;
            }
        }
        for (int i = 0; i < n; ++i) {
            if (nv[i] > 0 && child[i] != EMPTY) {
                int prev = EMPTY;
                int maxSize = EMPTY;
                int largestPrev = EMPTY;
                int largest = EMPTY;
                for (int f = child[i]; f != EMPTY; f = sibling[f]) {
                    if (size[f] >= maxSize) {
                        maxSize = size[f];
                        largestPrev = prev;
                        largest = f;
                    }
                    prev = f;
                }
                final int after = sibling[largest];
                if (after != EMPTY) {
                    if (largestPrev == EMPTY) {
                        child[i] = after;
                    } else {
                        sibling[largestPrev] = after;
                    }
                    sibling[largest] = EMPTY;
                    sibling[prev] = largest;
                }
            }
        }
        Arrays.fill(order, EMPTY);
        int k = 0;
        // Explicit stack avoids recursion on deep elimination trees.
        for (int i = 0; i < n; ++i) {
            if (parent[i] == EMPTY && nv[i] > 0) {
                int top = 0;
                stack[0] = i;
                while (top >= 0) {
                    final int e = stack[top];
                    if (child[e] != EMPTY) {
                        for (int f = child[e]; f != EMPTY; f = sibling[f]) {
                            ++top;
                        }
                        int h = top;
                        for (int f = child[e]; f != EMPTY; f = sibling[f]) {
                            stack[h--] = f;
                        }
                        child[e] = EMPTY;
                    } else {
                        --top;
                        order[e] = k++;
                    }
                }
            }
        }
    }

    /** Report an invalid structure or unsupported workspace size. */
    private static MathIllegalArgumentException invalid(final String message) {
        return new MathIllegalArgumentException(LocalizedCoreFormats.SIMPLE_MESSAGE, message);
    }
}
