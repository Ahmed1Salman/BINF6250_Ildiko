# Introduction

This project extends our Project 08 hidden Markov model code with the Forward, Backward, and Forward-Backward algorithms. Where Viterbi finds the single most probable path, these algorithms consider every possible path. Forward fills a table from left to right and sums its last column to get the probability of the whole sequence, P(x). Backward fills a table from right to left and recovers the same P(x). Forward-Backward combines the two tables to give the posterior probability of each state at each position, following Rabiner (1989) and Chapter 3 of Durbin et al. (1998).

The Project 08 HMM class now lives in classHMM.py, which is imported into project09.ipynb, so both files must be downloaded together. The new algorithms are written as functions that take the model as input, which keeps the model separate from the algorithms that use it.

To prevent underflow, all calculations are done in log space, and sums use NumPy's `np.logaddexp.reduce()`. Forward and Backward results are compared with a relative tolerance of 10⁻⁹ on the log scale, because rounding error grows with sequence length and a fixed tolerance would eventually reject correct results.

All required functionality was completed. The notebook tests the functions on hand-calculated examples, the example from the project instructions, the example from the Module 09 lecture, a three-state model, zero probabilities, invalid inputs, and a 6,000-symbol sequence. It also includes an example where posterior decoding gives a different path than Viterbi.

# Pseudocode

```
# classHMM.py: the Project 08 HMM class, unchanged (model, validate(), check_observations(), log tables, viterbi_algorithm())
# project09.ipynb imports it and adds three functions that take the model as input

from classHMM import HMM
TOLERANCE = 1e-9    # relative tolerance on log P(x); absolute check on posterior column sums

forward(hmm, observations):
  hmm.check_observations(observations)
  forward_matrix = grid of -inf, rows = hmm.states, columns = positions

  # first column, same as Viterbi
  for state in hmm.states:
    forward_matrix[state, 0] = log_init[state] + log_emit[state][observations[0]]

  # left to right: ADD every way in (Viterbi took the max)
  for column in 1 .. last:
    for current_state in hmm.states:
      incoming = [forward_matrix[previous, column-1] + log_trans[previous][current_state] for every previous state]
      forward_matrix[current_state, column] = np.logaddexp.reduce(incoming) + log_emit[current_state][observations[column]]

  log_prob = np.logaddexp.reduce(last column of forward_matrix)
  return forward_matrix, log_prob

backward(hmm, observations):
  hmm.check_observations(observations)
  backward_matrix = grid of -inf; last column = 0    # log(1): nothing left to explain

  # right to left: emission comes from the NEXT position
  for column in second-to-last .. 0:
    for current_state in hmm.states:
      outgoing = [log_trans[current_state][next] + log_emit[next][observations[column+1]] + backward_matrix[next, column+1] for every next state]
      backward_matrix[current_state, column] = np.logaddexp.reduce(outgoing)

  # finish: start x first emission x backward value (the instructions' formula leaves out the first two)
  log_prob = np.logaddexp.reduce([log_init[s] + log_emit[s][observations[0]] + backward_matrix[s, 0] for every state s])
  return backward_matrix, log_prob

forward_backward(hmm, observations):
  forward_matrix, forward_log_prob = forward(hmm, observations)
  backward_matrix, backward_log_prob = backward(hmm, observations)
  if not np.isclose(forward_log_prob, backward_log_prob, rtol=TOLERANCE, atol=0): raise ValueError

  posterior = np.exp(forward_matrix + backward_matrix - forward_log_prob)    # multiply, divide by P(x)
  if not np.allclose(posterior.sum(axis=0), 1, rtol=TOLERANCE, atol=0): raise ValueError

  return {"posterior", "forward", "backward", "log_prob"}    # everything Baum-Welch will need
```

# Results


# Successes


# Struggles


# Personal Reflection
### Ildiko Polyak

Reading the primer, the lecture, and Chapter 3 of Durbin et al. before our meeting helped me come in with a clear plan. Seeing that the Forward algorithm is the same as Viterbi except that it adds every way into a box instead of keeping the best one Marcus about posterior decoding helped us decide where the project should end.  The hardest part for me was the tolerance. At first a smaller tolerance seemed better, but seeing that rounding error grows with sequence length showed me why a relative tolerance on the log scale is the right choice. I also learned that a notebook can't simply be imported like a Python file, and Ahmed's choice to write the algorithms as functions separate from the model was a new way of thinking about design for me. I'm curious to see how that choice works for Baum-Welch in the next project.

The overall concepts for this project were not that difficult, but I am still intimidated to start and surprised to find that I am catching on much quicker than I have been during the semester.  I really enjoy working with my group, we have a nice flow of wroking together to conceptualize the project from the start and then learning from each others strengths along the way as the project comes together.

### Selin Uenal


### Ahmed Salman
Deciding over how to design the project to make it easy for the user to read, import, and use was an important step in this project. We had the option to write everything in one class as we did for the previous project, or separate the core of the HMM and the functions that use it. We decided that keeping the HMM model itself and the functions that need the model separate would make it easier to read and build upon the model. The HMM model is made up of the initial, transition, and emission probabilities plus the matrices and the validation for them. You might see that the Viterbi Algorithm is still in the class, even though we separated the rest of the algorithm, and separating it from the class would be the next goal. I would love to hear what other people think the class should contain compared to what should be left as functions outside. Do you keep everything in? Why? This is still a point of conversation for us and I would like to know what you think.

# Citations

Durbin, R., Eddy, S. R., Krogh, A., & Mitchison, G. (1998). Biological sequence analysis: Probabilistic models of proteins and nucleic acids. Cambridge University Press. https://doi.org/10.1017/CBO9780511790492

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. Nature, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 77(2), 257–286. https://doi.org/10.1109/5.18626

# Generative AI Appendix

Anthropic Claude AI (Opus 5.5) was used to explain the tolerance concepts for the project as well as NumPy's `np.logaddexp.reduce()` usage.
