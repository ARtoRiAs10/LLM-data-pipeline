Feature: LLM pretraining data pipeline stages
  As a data engineer
  I want raw documents deduped, quality-filtered, tokenized and sharded
  So that training can stream clean parquet shards with full lineage

  Scenario: Exact duplicates are removed, distinct documents kept
    Given a document "the transformer relies on self-attention mechanisms"
    And an exact copy of that document with a new id
    And a distinct document about sourdough bread fermentation
    When exact deduplication runs
    Then 2 documents remain
    And the copy is reported as an exact duplicate

  Scenario: Fluent text passes quality filtering, spam does not
    Given a fluent English paragraph about distributed systems
    And a short symbol-heavy spam document
    When quality assessment runs on both documents
    Then the fluent document passes
    And the spam document is rejected for length or symbol ratio

  Scenario: Malformed raw records are quarantined, not dropped silently
    Given a batch with one valid document and one record missing its text
    When the core pipeline runs on the batch
    Then the valid document is processed
    And the malformed record is counted as quarantined in the run metrics

  Scenario: End to end run writes shards with lineage sidecars
    Given raw documents written under an isolated pipeline root
    When the core pipeline runs with run id "bdd-e2e"
    Then at least one parquet shard exists
    And every shard has a matching lineage sidecar
    And a pipeline metrics record was logged
