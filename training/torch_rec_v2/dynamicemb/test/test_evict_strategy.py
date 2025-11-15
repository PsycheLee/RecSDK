import pytest
import dynamicemb_extensions as de

class EvictStrategyOptions:
    def __init__(self):
        self.evict_strategy_lru = de.EvictStrategy.kLru
        self.evict_strategy_lfu = de.EvictStrategy.kLfu
        self.evict_strategy_epoch_lru = de.EvictStrategy.kEpochLru
        self.evict_strategy_epoch_lfu = de.EvictStrategy.kEpochLfu
        self.evict_strategy_customized = de.EvictStrategy.kCustomized

@pytest.fixture
def evict_strategy_options():
    return EvictStrategyOptions()

def test_evict_strategy(evict_strategy_options: EvictStrategyOptions):
    assert evict_strategy_options.evict_strategy_lru == de.EvictStrategy.kLru
    assert evict_strategy_options.evict_strategy_lfu == de.EvictStrategy.kLfu
    assert evict_strategy_options.evict_strategy_epoch_lru == de.EvictStrategy.kEpochLru
    assert evict_strategy_options.evict_strategy_epoch_lfu == de.EvictStrategy.kEpochLfu
    assert evict_strategy_options.evict_strategy_customized == de.EvictStrategy.kCustomized
    