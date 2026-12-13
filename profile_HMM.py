# The order of the methods is the order the data flows through them:
# read_msa() → __init__() → classify_columns() → build_states() → allowed_transitions() → label_paths() → count_paths() → 
# → estimate_emissions() / estimate_transitions() → profile_forward() / profile_viterbi() → forward_log_odds() →
# viterbi_log_odds() → classify() → export_json()

# If the ujson package isn't installed, to_json() ignores precision and always rounds to 2 significant digits

from HMM import HMM, to_json   # starter file (decision 8)
import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"   # 20 letters (decision 5)


def read_msa(path: str) -> dict[str, str]:
    """Read an aligned FASTA file into {name: aligned_sequence}.

    Args:
        path (str): path to a FASTA file (training MSA or test sequences)

    Returns:
        dict[str, str]: sequence name -> sequence, gaps kept as '-'

    Examples:
        >>> read_msa("phmm_train_motif1.fasta")["seq2"]
        'V---N'
    """

    records = {}
    name = None

    with open(path) as file:
        for line in file:
            line = line.strip()

            if line.startswith(">"):
                name = line[1:]
                records[name] = ""
            elif line:
                records[name] += line.upper()

    return records

class ProfileHMM(HMM):
    """Profile HMM built from a multiple sequence alignment.

    Inherits from HMM (HMM.py). The five inherited algorithms are not changed.
    __init__ and the parameter setters are replaced (decision 8).
    """

    def __init__(self, msa: dict[str, str], pseudo_emit: float = 1.0,
                 pseudo_trans: float = 1.0, alphabet: str = AMINO_ACIDS) -> None:
        """Build the topology and estimate all parameters from the MSA.

        Args:
            msa (dict[str, str]): output of read_msa()
            pseudo_emit (float): b for match emissions (decision 5)
            pseudo_trans (float): alpha for allowed transitions (decision 7)
            alphabet (str): emission alphabet

        Examples:
            >>> phmm = ProfileHMM(read_msa("phmm_train_motif1.fasta"))
            >>> phmm.L
            3
        """

        # does not call super().__init__() because the parent's setters reject our model, decision 8
        self.msa = msa
        self.pseudo_emit = pseudo_emit
        self.pseudo_trans = pseudo_trans
        self.alphabet = alphabet
        self._precision = 3

        self.L = sum(self.classify_columns())
        self.hidden_states = self.build_states()
        self.allowed = self.allowed_transitions()

        emit_counts, trans_counts = self.count_paths()

        init = {s: 0.0 for s in self.hidden_states}
        init["M0"] = 1.0
        self.init_probs = init

        self.emit_probs = self.estimate_emissions(emit_counts)
        self.trans_probs = self.estimate_transitions(trans_counts)

    # replaced setters, decision 8
    @property
    def hidden_states(self) -> list[str]:
        """Return the list of hidden state names."""
        return self._hidden_states

    @hidden_states.setter
    def hidden_states(self, states: list[str]) -> None:
        """Validate and store hidden states as a list to preserve multi-character state names."""
        
        if not isinstance(states, list):  # we always pass a list of names
            raise TypeError("hidden_states must be a list of state names")
        self._hidden_states = states  # kept as a list, never glued into one string

    @property
    def init_probs(self) -> dict[str, float]:
        """Return the initial state probabilities."""
        return self._initial

    @init_probs.setter
    def init_probs(self, init: dict[str, float]) -> None:
        """Validate and store the initial state probabilities."""

        if set(init) != set(self.hidden_states):  # one entry for every state
            raise ValueError("init_probs needs exactly one entry per state")
        if not np.isclose(sum(init.values()), 1):  # should be M0 = 1, all others 0
            raise ValueError("init_probs must sum to 1")
        self._initial = init

    @property
    def trans_probs(self) -> dict[str, dict[str, float]]:
        """Return the transition probabilities."""
        return self._transition

    @trans_probs.setter
    def trans_probs(self, trans: dict[str, dict[str, float]]) -> None:
        """Validate and store transition probabilities while preserving the allowed profile HMM topology."""

        for state, row in trans.items():  # check one row at a time
            if any(p > 0 for t, p in row.items() if t not in self.allowed[state]):
                raise ValueError(f"{state} has a forbidden arrow above 0")  # decision 7
            if self.allowed[state] and not np.isclose(sum(row.values()), 1):
                raise ValueError(f"{state} row must sum to 1")  # End has no arrows, so its row of 0s is skipped
        self._transition = trans

    @property
    def emit_probs(self) -> dict[str, dict[str, float]]:
        """Return the emission probabilities."""
        return self._emission

    @emit_probs.setter
    def emit_probs(self, emit: dict[str, dict[str, float]]) -> None:
        """Validate and store emission probabilities for emitting states."""
        
        for state, row in emit.items():  # check one row at a time
            if state.startswith("D") or state in ("M0", f"M{self.L + 1}"):
                raise ValueError(f"{state} is silent and must not have an emission row")
            if set(row) != set(self.alphabet):  # all 20 letters present
                raise ValueError(f"{state} needs a probability for every letter")
            if not np.isclose(sum(row.values()), 1):
                raise ValueError(f"{state} row must sum to 1")
        self._emission = emit

    def classify_columns(self) -> list[bool]:
        """Mark each MSA column as match (True) or insert (False). Decisions 1.

        Returns:
            list[bool]: one entry per column

        Examples:
            >>> phmm.classify_columns()      # motif1
            [True, True, False, False, True]
        """

        seqs = list(self.msa.values())  # just the aligned strings, names not needed
        n_seqs = len(seqs)  # 4 for motif1, 5 for motif2

        if not seqs:
            raise ValueError("MSA must contain at least one sequence")
        
        n_cols = len(seqs[0])  # 5 for motif1, 6 for motif2

        if any(len(s) != n_cols for s in seqs):
            raise ValueError("All aligned sequences must be the same length")

        is_match = []  # will hold True or False for each column

        for col in range(n_cols):
            n_gaps = sum(s[col] == "-" for s in seqs)
            is_match.append(n_gaps < n_seqs / 2)

        return is_match

    def build_states(self) -> list[str]:
        """List all 3L+3 state names in a fixed order. Decision 3.

        Returns:
            list[str]: e.g. ['M0', 'I0', 'M1', 'I1', 'D1', ..., 'M4']

        Examples:
            >>> len(phmm.build_states())     # motif1, L = 3
            12
        """

        states = ["M0", "I0"]  # Begin is M0, and I0 lets letters come before the first match
        for k in range(1, self.L + 1):  # one group of three states per match column
            states += [f"M{k}", f"I{k}", f"D{k}"]  # match, insert and delete for position k
        states.append(f"M{self.L + 1}")  # End is M{L+1}, which is M4 for motif1
        return states  # 3L + 3 names in a list, never glued into one string

    def allowed_transitions(self) -> dict[str, list[str]]:
        """For each state, the states it is allowed to move to. Decision 4.

        Returns:
            dict[str, list[str]]: from_state -> list of to_states

        Examples:
            >>> phmm.allowed_transitions()["D2"]
            ['D3', 'M3', 'I2']
        """

        allowed = {}  # will hold from_state -> list of to_states
        for k in range(0, self.L + 1):  # positions 0 to L, position 0 is Begin and I0
            nxt = f"M{k + 1}"  # the next match state, which is End when k == L
            to_D = [f"D{k + 1}"] if k < self.L else []  # there is no D{L+1}
            allowed[f"M{k}"] = [nxt, f"I{k}"] + to_D  # M0 is Begin, so Begin goes to M1, I0, D1
            allowed[f"I{k}"] = [f"I{k}", nxt] + to_D  # an insert state can loop on itself
            if k >= 1:  # there is no D0
                allowed[f"D{k}"] = to_D + [nxt, f"I{k}"]  # D2 goes to D3, M3, I2
        allowed[f"M{self.L + 1}"] = []  # End has no arrows out
        return allowed

    def label_paths(self) -> dict[str, list[tuple[str, str | None]]]:
        """Turn each aligned sequence into its state path (Phase 1 by hand).

        Returns:
            dict: seq name -> list of (state, letter); letter is None for D states

        Examples:
            >>> phmm.label_paths()["seq2"]
            [('M0', None), ('M1', 'V'), ('D2', None), ('M3', 'N'), ('M4', None)]
        """

        is_match = self.classify_columns()  # [True, True, False, False, True] for motif1
        paths = {}  # will hold seq name -> list of (state, letter)
        for name, seq in self.msa.items():  # label one sequence at a time
            path = [("M0", None)]  # every path starts at Begin
            k = 0  # the last match position passed, so inserts go to I{k}, decision 2
            for col, letter in enumerate(seq):  # walk along the columns
                if is_match[col]:  # match column
                    k += 1  # move to the next model position
                    if letter == "-":
                        path.append((f"D{k}", None))  # gap in a match column is a delete state
                    else:
                        path.append((f"M{k}", letter))  # letter in a match column
                elif letter != "-":  # insert column with a letter
                    path.append((f"I{k}", letter))  # seq4's A and D land in I2
                # a gap in an insert column is skipped, nothing is added
            path.append((f"M{self.L + 1}", None))  # every path ends at End
            paths[name] = path
        return paths


    def count_paths(self) -> tuple[dict, dict]:
        """Count emissions and transitions over all labelled paths (Phase 1 table).

        Returns:
            tuple: (emit_counts, trans_counts), both dict of dict of int

        Examples:
            >>> emit_counts, trans_counts = phmm.count_paths()
            >>> emit_counts["M1"]
            {'V': 3, 'I': 1}
            >>> trans_counts["M1"]
            {'M2': 3, 'D2': 1}
        """

        paths = self.label_paths()  # seq name -> list of (state, letter)
        emit_counts = {s: {} for s in self.hidden_states}  # will hold state -> {letter: count}
        trans_counts = {s: {} for s in self.hidden_states}  # will hold from_state -> {to_state: count}
        for path in paths.values():  # one sequence at a time
            for state, letter in path:  # every step on the path
                if letter is not None:  # D states, Begin and End have no letter
                    emit_counts[state][letter] = emit_counts[state].get(letter, 0) + 1
            for (from_state, _), (to_state, _) in zip(path, path[1:]):  # each neighbouring pair is one arrow
                trans_counts[from_state][to_state] = trans_counts[from_state].get(to_state, 0) + 1
        return emit_counts, trans_counts  # emit_counts["M1"] is {"V": 3, "I": 1}


    def estimate_emissions(self, emit_counts: dict) -> dict[str, dict[str, float]]:
        """Match states use (count + b)/(total + 20b); insert states uniform 1/20;
        D states have no row. Decisions 5, 6.

        Examples:
            >>> round(phmm.emit_probs["M1"]["V"], 3)    # 4/24
            0.167
        """
        emit = {}  # will hold state -> {letter: probability}
        n_letters = len(self.alphabet)  # 20
        for state in self.hidden_states:
            if state in ("M0", f"M{self.L + 1}"):  # Begin and End are silent
                continue
            if state.startswith("M"):  # real match states M1 to ML
                counts = emit_counts[state]  # {"V": 3, "I": 1} for M1
                total = sum(counts.values())  # 4 for M1
                b = self.pseudo_emit  # 1
                emit[state] = {a: (counts.get(a, 0) + b) / (total + n_letters * b)
                               for a in self.alphabet}  # the instructions' formula, V in M1 is 4/24
            elif state.startswith("I"):  # insert states
                emit[state] = {a: 1 / n_letters for a in self.alphabet}  # uniform 1/20, decision 6
            # D states are silent and get no row
        return emit

    def estimate_transitions(self, trans_counts: dict) -> dict[str, dict[str, float]]:
        """(count + alpha) over allowed arrows only; forbidden arrows = 0. Decision 7.

        Examples:
            >>> round(phmm.trans_probs["M1"]["M2"], 3)  # 4/7
            0.571
        """
        trans = {}  # will hold from_state -> {to_state: probability}
        alpha = self.pseudo_trans  # 1
        for state in self.hidden_states:
            trans[state] = {s: 0.0 for s in self.hidden_states}  # every arrow starts at 0, forbidden ones stay 0
            targets = self.allowed[state]  # the allowed arrows for this state
            if not targets:  # End has no arrows out, so its row stays all 0
                continue
            counts = trans_counts[state]  # {"M2": 3, "D2": 1} for M1
            total = sum(counts.get(t, 0) for t in targets) + alpha * len(targets)  # 4 + 3 = 7 for M1
            for t in targets:  # pseudocount only on allowed arrows
                trans[state][t] = (counts.get(t, 0) + alpha) / total  # M1 to M2 is 4/7
        return trans
        ...

    def profile_forward(self, sequence: str) -> tuple[float, dict]:  #****CORE OF PROJECT*****
        """Log P(sequence | model), summed over all paths, D states at the same
        position, End included (Durbin p.153). Decisions 8, 9.

        Returns:
            tuple: (log_prob, forward lattice)
        """
        #Setup
        seq = sequence.upper()  # test letters in the same case as the alphabet
        n = len(seq)  # 5 for every test sequence
        end = f"M{self.L + 1}"  # End state, M4 for motif1
        with np.errstate(divide="ignore"):  # log(0) becomes -inf without a warning, decision 9
            log_t = {a: {b: np.log(p) for b, p in row.items()} for a, row in self.trans_probs.items()}
            log_e = {s: {c: np.log(p) for c, p in row.items()} for s, row in self.emit_probs.items()}
        preds = {s: [] for s in self.hidden_states}  # will hold state -> states that can arrive there
        for from_state, targets in self.allowed.items():  # flip the allowed table around
            for to_state in targets:
                preds[to_state].append(from_state)  # preds["M3"] is ["M2", "I2", "D2"]

        F = {s: np.full(n + 1, -np.inf) for s in self.hidden_states}  # the lattice, everything starts at log(0)
        F["M0"][0] = 0.0  # log(1), every path is at Begin before any letter
        for i in range(0, n + 1):  # columns 0 to n
            for state in self.hidden_states:  # build_states() order, so D_k can use D_{k-1} in the same column
                if state in ("M0", end):  # Begin is already set and End is done after the loop
                    continue
                if state.startswith("D"):  # silent, uses the same column i
                    F[state][i] = np.logaddexp.reduce(
                        [F[p][i] + log_t[p][state] for p in preds[state]])  # sum over arrivals, in log space
                elif i >= 1:  # M or I emits letter number i, uses column i - 1
                    F[state][i] = log_e[state][seq[i - 1]] + np.logaddexp.reduce(
                        [F[p][i - 1] + log_t[p][state] for p in preds[state]])  # emission plus sum over arrivals
        F[end][n] = np.logaddexp.reduce(
            [F[p][n] + log_t[p][end] for p in preds[end]])  # termination, M3, I3 or D3 into End
        return F[end][n], F  # log P(sequence | model) and the full lattice


    def profile_viterbi(self, sequence: str) -> tuple[float, list[str]]:
        """Best single path and its log probability. Decisions 8, 9.

        Returns:
            tuple: (log_prob, list of state names from M0 to End)
        """
        #Setup
        seq = sequence.upper()  # test letters in the same case as the alphabet
        n = len(seq)  # 5 for every test sequence
        end = f"M{self.L + 1}"  # End state, M4 for motif1
        with np.errstate(divide="ignore"):  # log(0) becomes -inf without a warning, decision 9
            log_t = {a: {b: np.log(p) for b, p in row.items()} for a, row in self.trans_probs.items()}
            log_e = {s: {c: np.log(p) for c, p in row.items()} for s, row in self.emit_probs.items()}
        preds = {s: [] for s in self.hidden_states}  # will hold state -> states that can arrive there
        for from_state, targets in self.allowed.items():  # flip the allowed table around
            for to_state in targets:
                preds[to_state].append(from_state)  # preds["M3"] is ["M2", "I2", "D2"]

        V = {s: np.full(n + 1, -np.inf) for s in self.hidden_states}  # best log score for each cell
        TB = {s: [None] * (n + 1) for s in self.hidden_states}  # will hold (previous state, previous column)
        V["M0"][0] = 0.0  # every path starts at Begin
        for i in range(0, n + 1):  # columns 0 to n
           for state in self.hidden_states:  # build_states() order again
               if state in ("M0", end):
                   continue
               silent = state.startswith("D")  # D states emit nothing
               if not silent and i == 0:  # M and I need a letter, so column 0 stays empty
                   continue
               col = i if silent else i - 1  # D looks at the same column, M and I look one back
               scores = {p: V[p][col] + log_t[p][state] for p in preds[state]}  # every way to arrive
               best = max(scores, key=scores.get)  # the single best arrival, max in place of sum
               V[state][i] = scores[best] + (0.0 if silent else log_e[state][seq[i - 1]])  # add emission if M or I
               TB[state][i] = (best, col)  # remember where the best arrival came from
        end_scores = {p: V[p][n] + log_t[p][end] for p in preds[end]}  # M3, I3 or D3 into End
        best = max(end_scores, key=end_scores.get)  # best last state before End
        best_log = end_scores[best]  # log probability of the best path
        path = [end]  # build the path backwards from End
        state, col = best, n
        while state != "M0":  # follow the traceback until Begin
           path.append(state)
           state, col = TB[state][col]  # step to where this state came from
        path.append("M0")  # add Begin
        return best_log, path[::-1]  # flip so it reads Begin to End, as a list of names


    def forward_log_odds(self, sequence: str) -> float:
        """profile_forward log prob minus uniform null, len(sequence) * log(1/20). Decision 10."""

        log_p, _ = self.profile_forward(sequence)  # log P(sequence | model), the lattice is not needed here
        log_null = len(sequence) * np.log(1 / len(self.alphabet))  # uniform null, 1/20 per letter
        return log_p - log_null  # above 0 means the model explains it better than random letters


    def viterbi_log_odds(self, sequence: str) -> float:
        """profile_viterbi log prob minus uniform null, len(sequence) * log(1/20). Decision 10."""

        log_p, _ = self.profile_viterbi(sequence)  # log P(sequence | model), the lattice is not needed here
        log_null = len(sequence) * np.log(1 / len(self.alphabet))  # uniform null, 1/20 per letter
        return log_p - log_null  # above 0 means the model explains it better than random letters


    def classify(self, sequence: str, threshold: float = 0.0) -> bool:
        """True if log_odds(sequence) > threshold. Decision 11."""

        return self.forward_log_odds(sequence) > threshold  # True means positive, threshold fixed at 0 before testing


    def export_json(self, precision: int = 3):
        """init, trans and emit as JSON strings using to_json() from HMM.py."""

        return {"init": to_json(self.init_probs, precision),  # to_json() from HMM.py, unchanged
               "trans": to_json(self.trans_probs, precision),
               "emit": to_json(self.emit_probs, precision)}


# didn't include a profile_backward() because instructions only require Forward and Viterbi, and
# Backward is needed for Baum-Welch, which we deferred