from mini_vllm.block_manager import BlockManager
from mini_vllm.sequence import Sequence


def test_chunked_prefill_and_decode_slots():
    bm = BlockManager(num_blocks=6, block_size=4)
    seq = Sequence(seq_id=0, token_ids=[10, 11, 12, 13, 14, 15], block_size=4)

    assert bm.match_prefix(seq) == 0
    assert bm.can_allocate(seq, 3)

    # Chunk 1: first 3 tokens -> needs 1 physical block (block 0)
    slots1 = bm.allocate_slots(seq, 3)
    assert seq.block_table == [0]
    assert slots1 == [0, 1, 2]
    bm.commit_blocks(seq, 3)
    assert seq.num_cached_tokens == 3
    assert bm.blocks[0].hash == -1  # not full yet

    # Chunk 2: remaining 3 prompt tokens (pos 3, 4, 5) -> block 0 fills, allocates block 1
    assert bm.can_allocate(seq, 3)
    slots2 = bm.allocate_slots(seq, 3)
    assert seq.block_table == [0, 1]
    assert slots2 == [3, 4, 5]
    bm.commit_blocks(seq, 3)
    assert seq.num_cached_tokens == 6
    assert bm.blocks[0].hash != -1
    assert bm.blocks[0].token_ids == [10, 11, 12, 13]
    assert bm.blocks[1].hash == -1

    # Decode steps: pos 6, 7 fill block 1 without allocating a new block
    for tok, expected_slot in [(16, 6), (17, 7)]:
        seq.append_token(tok)
        assert bm._needed_blocks(seq, 1) == 0
        slots = bm.allocate_slots(seq, 1)
        assert slots == [expected_slot]
        bm.commit_blocks(seq, 1)

    assert seq.block_table == [0, 1]
    assert bm.blocks[1].hash != -1
    assert bm.blocks[1].token_ids == [14, 15, 16, 17]

    # Next decode step crosses block boundary -> allocates block 2
    seq.append_token(18)
    assert bm._needed_blocks(seq, 1) == 1
    slots = bm.allocate_slots(seq, 1)
    assert seq.block_table == [0, 1, 2]
    assert slots == [8]
    bm.commit_blocks(seq, 1)

    # Free releases all 3 blocks back to free_block_ids
    bm.free(seq)
    assert seq.block_table == []
    assert seq.num_cached_tokens == 0
    assert bm.used_block_ids == set()
    assert len(bm.free_block_ids) == 6


def test_prefix_caching_shared_and_full_hit_boundary():
    bm = BlockManager(num_blocks=8, block_size=4)

    # Request A: 8 tokens (2 full blocks)
    seq_a = Sequence(seq_id=0, token_ids=[1, 2, 3, 4, 5, 6, 7, 8], block_size=4)
    bm.allocate_slots(seq_a, 8)
    bm.commit_blocks(seq_a, 8)
    assert seq_a.block_table == [0, 1]
    assert bm.blocks[0].ref_count == 1
    assert bm.blocks[1].ref_count == 1

    # Request B shares first block [1, 2, 3, 4], diverges on second block
    seq_b = Sequence(seq_id=1, token_ids=[1, 2, 3, 4, 99, 100], block_size=4)
    hit = bm.match_prefix(seq_b)
    assert hit == 4
    assert seq_b.block_table == [0]
    assert bm.blocks[0].ref_count == 2
    slots_b = bm.allocate_slots(seq_b, 2)
    assert seq_b.block_table == [0, 2]
    assert slots_b == [8, 9]
    bm.commit_blocks(seq_b, 2)

    # Request C has 100% identical 8-token prompt -> must leave >= 1 token uncached for logits!
    seq_c = Sequence(seq_id=2, token_ids=[1, 2, 3, 4, 5, 6, 7, 8], block_size=4)
    hit_c = bm.match_prefix(seq_c)
    assert hit_c == 4
    assert seq_c.num_uncomputed_tokens == 4
    assert seq_c.block_table == [0]
    assert bm.blocks[0].ref_count == 3

    # Request D has 9 tokens extending A -> hits BOTH full blocks (8 tokens), leaves 1 uncached
    seq_d = Sequence(seq_id=3, token_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9], block_size=4)
    hit_d = bm.match_prefix(seq_d)
    assert hit_d == 8
    assert seq_d.num_uncomputed_tokens == 1
    assert seq_d.block_table == [0, 1]
    assert bm.blocks[0].ref_count == 4
    assert bm.blocks[1].ref_count == 2

    for s in (seq_a, seq_b, seq_c, seq_d):
        bm.free(s)
    assert bm.used_block_ids == set()
    assert all(b.ref_count == 0 for b in bm.blocks)


def test_lazy_eviction_revival_and_lru_order():
    bm = BlockManager(num_blocks=3, block_size=4)

    # Seq 0 uses blocks [0, 1] (prefix block 0 + suffix block 1)
    seq0 = Sequence(seq_id=0, token_ids=[1, 2, 3, 4, 5, 6, 7, 8], block_size=4)
    bm.allocate_slots(seq0, 8)
    bm.commit_blocks(seq0, 8)
    bm.free(seq0)

    # Reverse-order free keeps block 0 at the tail of free_block_ids (evicted last): [2, 1, 0]
    assert list(bm.free_block_ids) == [2, 1, 0]

    # Revive cached block 0 from free_block_ids before eviction
    seq1 = Sequence(seq_id=1, token_ids=[1, 2, 3, 4, 99], block_size=4)
    assert bm.match_prefix(seq1) == 4
    assert seq1.block_table == [0]
    assert 0 in bm.used_block_ids
    assert 0 not in bm.free_block_ids
    assert bm.blocks[0].ref_count == 1
    bm.free(seq1)

    # Now exhaust all 3 blocks with an unrelated sequence -> evicts old hashes cleanly
    seq2 = Sequence(seq_id=2, token_ids=list(range(100, 112)), block_size=4)
    assert bm.can_allocate(seq2, 12)
    bm.allocate_slots(seq2, 12)
    bm.commit_blocks(seq2, 12)
    assert len(bm.free_block_ids) == 0

    # Old prefix [1, 2, 3, 4] must no longer hit after eviction
    seq3 = Sequence(seq_id=3, token_ids=[1, 2, 3, 4, 99], block_size=4)
    assert bm.match_prefix(seq3) == 0
    assert not bm.can_allocate(seq3, 5)


def test_hash_collision_guard():
    bm = BlockManager(num_blocks=4, block_size=4)
    seq0 = Sequence(seq_id=0, token_ids=[1, 2, 3, 4, 5], block_size=4)
    bm.allocate_slots(seq0, 5)
    bm.commit_blocks(seq0, 5)

    # Simulate a hash collision pointing to block 0 with different tokens
    h_other = bm.compute_hash([9, 9, 9, 9], -1)
    bm.hash_to_block_id[h_other] = seq0.block_table[0]

    seq1 = Sequence(seq_id=1, token_ids=[9, 9, 9, 9, 5], block_size=4)
    assert bm.match_prefix(seq1) == 0
    assert seq1.block_table == []
