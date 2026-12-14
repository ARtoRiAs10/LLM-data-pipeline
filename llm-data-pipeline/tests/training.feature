Feature: Tiny LM training inputs
  As a training engineer
  I want the model and dataset to behave predictably
  So that short smoke training runs are trustworthy

  Scenario: Model forward and backward pass
    Given a tiny decoder language model
    When I run a forward and backward pass on random token ids
    Then logits have shape batch by sequence by vocab
    And the embedding gradient is populated

  Scenario: Dataset windows come from parquet shards
    Given a parquet shard of token ids under an isolated root
    When the sharded token dataset is iterated
    Then every example has the configured sequence length
