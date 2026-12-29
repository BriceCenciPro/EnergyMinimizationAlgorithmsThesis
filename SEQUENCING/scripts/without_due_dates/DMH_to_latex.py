"""Generate a concise LaTeX pseudocode description of DMH._solve."""

from pathlib import Path


LATEX_PSEUDOCODE = r"""\begin{algorithm}
\caption{Double Matching Heuristic (DMH)}
\label{alg:dmh}
\begin{algorithmic}[1]
\Require Totes $\mathcal{T}$, batch-cost rule, dispersion limit $\alpha$,
         tier capacity $c$, percentile limit $\delta$
\Ensure A partition of $\mathcal{T}$ and its processing times
\State Generate feasible tote pairs; compute their costs
\State Remove pairs violating the dispersion or percentile limits
\State $M_1\gets$ minimum-weight maximum-cardinality matching on tote pairs
\State Create a graph whose nodes are the pairs in $M_1$
\ForAll{unordered pairs $(P_1,P_2)$ in $M_1$}
    \State $Q\gets P_1\cup P_2$
    \If{$Q$ satisfies tier capacity, dispersion, and percentile limits}
        \State Compute the cost of $Q$
        \State Add an edge between $P_1$ and $P_2$ with weight $C(Q)$
    \EndIf
\EndFor
\State $M_2\gets$ minimum-weight maximum-cardinality matching on this graph
\State Initialize selected subsets and processing times with the quadruplets
       represented by $M_2$
\State $\mathcal{R}\gets$ unmatched totes from $M_1$ and totes from pairs
       unmatched in $M_2$
\ForAll{consecutive groups $G$ of at most four totes in $\mathcal{R}$}
\State $\mathcal{B}\gets\{G\}$
    \If{$G$ violates the percentile limit}
        \State $\mathcal{B}\gets\{\{t\}:t\in G\}$
    \EndIf
    \ForAll{$B\in\mathcal{B}$}
        \If{$B$ violates the percentile limit}
            \State Raise an error: no valid residual partition exists
        \EndIf
        \State Compute $C(B)$ and its processing time
        \State Append the sorted $B$ and its processing time
    \EndFor
\EndFor
\State Verify that selected subsets partition $\mathcal{T}$
\State \Return selected subsets and processing times
\end{algorithmic}
\end{algorithm}
"""


def write_pseudocode(output_path: Path | None = None) -> Path:
    """Write the algorithm-only LaTeX snippet beside this script by default."""
    if output_path is None:
        output_path = Path(__file__).with_suffix(".tex")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(LATEX_PSEUDOCODE, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    print(write_pseudocode())
