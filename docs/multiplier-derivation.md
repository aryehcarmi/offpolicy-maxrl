# Independent finite-group multiplier derivation

This calculation uses only [methods.md](methods.md) and [toy.md](toy.md).
Fix one puzzle, an integer group size \(N\ge1\), binary reward \(r(y)\),
target policy \(\pi_\theta\), and fixed sampler \(\nu\). Write
\(p_n=\sum_y\pi_\theta(y)r(y)\), \(p_o=\sum_y\nu(y)r(y)\),
\(S(y)=\nabla_\theta\log\pi_\theta(y)\), and
\(a_N(p)=\sum_{j=0}^{N-1}(1-p)^j\). Assume differentiability, interchange of
gradient and sum, and sampler support wherever a rewarded target response has
positive probability. In particular, the importance-sampling calculation below
requires \(p_o>0\) when the target can succeed. Weights are uncapped
\(W(y)=\pi_\theta(y)/\nu(y)\); empty groups contribute zero.

**1. The rewarded score sum is a probability gradient.** The score identity
\(\pi_\theta(y)S(y)=\nabla_\theta\pi_\theta(y)\), and fixed reward, imply
\[
\sum_y\pi_\theta(y)r(y)S(y)=\nabla_\theta p_n.
\]
Consequently \(E_\pi[S(Y)\mid r(Y)=1]=\nabla p_n/p_n\) for \(p_n>0\).
Under the sampler, cancellation of \(\nu\) gives
\[
E_\nu[W(Y)S(Y)\mid r(Y)=1]
=\frac{\sum_y\nu(y)r(y)\pi_\theta(y)S(y)/\nu(y)}{p_o}
=\frac{\nabla p_n}{p_o}.
\]
Support is necessary for this cancellation; a sampler that never draws a
rewarded target outcome cannot recover its gradient.

**2. Condition on the number of successes.** For independent draws, the
success count \(K\) is binomial with parameters \((N,p)\). Given \(K=k>0\),
the successful responses have the success-conditioned distribution of the
drawing policy. By linearity, the mean of their \(k\) scores (or weighted
scores) therefore has the conditional expectation in step 1, irrespective of
\(k\). This does not assert independence after forgetting the success positions.
The total probability of a nonempty group is \(q_N(p)=1-(1-p)^N\).
Including the zero update at \(K=0\), the law of total expectation yields
\[
E[\widehat g_{\rm Fresh}]=\frac{q_N(p_n)}{p_n}\nabla p_n,
\qquad
E[\widehat g_{\rm Count}]=\frac{q_N(p_o)}{p_o}\nabla p_n.
\]

**3. Remove the apparent division at zero.** The finite geometric-sum
identity is \(p\,a_N(p)=1-(1-p)^N\). Thus, for positive solve rates,
\[
E[\widehat g_{\rm Fresh}]=a_N(p_n)\nabla p_n,
\qquad E[\widehat g_{\rm Count}]=a_N(p_o)\nabla p_n.
\]
The polynomial itself is defined at zero: \(a_N(0)=\sum_{j=0}^{N-1}1=N\).
This continuous extension does **not** grant missing sampler support.
Since \(a_N(p)>0\) for \(p\in[0,1]\), multiplying Count by the deterministic,
puzzle-specific factor \(a_N(p_n)/a_N(p_o)\) gives Fresh's expected update.
It is an expectation identity, not equality of individual sampled updates.

**Checks and scope.** At \(N=1\), both sums are one. With no lag, or equal
solve rates but a different mix of correct answers, the ratio is one. At
\(N=8\), the ratios for \(0.05\to0.20\) and its reverse round to **0.62** and
**1.62**; these two-decimal displays are not exact constants. The accompanying
independent test enumerates all ordered four-outcome groups and checks all four
logit-gradient coordinates at absolute tolerance \(10^{-12}\). The identity
concerns the uncapped, success-only Count estimator; it does not establish the
same correction for clipping, score centering, or a single factor across puzzles.
