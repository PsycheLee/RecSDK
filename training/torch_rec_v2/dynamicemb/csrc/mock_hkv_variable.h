
#ifndef MOCK_HKV_VARIABLE_H
#define MOCK_HKV_VARIABLE_H

#include "dynamic_variable_base.h"
#include <string>

namespace dyn_emb {

template <typename KeyType, typename ValueType,
          EvictStrategy Strategy = EvictStrategy::kLru>
class HKVVariable : public DynamicVariableBase {
public:
  HKVVariable(DataType keyType, DataType valueType, int64_t dim,
              int64_t initCapacity, size_t maxCapacity,
              size_t maxHbmForVectors = 0, size_t maxBucketSize = 128,
              float maxLoadFactor = 0.5f, int blockSize = 128,
              int ioBlockSize = 1024, int deviceId = -1,
              bool ioByCpu = false, bool useConstantMemory = false,
              int reservedKeyStartBit = 0,
              size_t numOfBucketsPerAlloc = 1,
              const InitializerArgs &initializer = InitializerArgs(),
              const SafeCheckMode safeCheckMode = SafeCheckMode::IGNORE,
              const OptimizerType optimizerType = OptimizerType::Null);

  ~HKVVariable() override;

  int64_t GetMaxCapacity() override;

  DataType GetKeyType() override;
  DataType GetValueType() override;

  EvictStrategy GetEvictStrategy() const override;

  const InitializerArgs &GetInitializerArgs() const override;

private:
  
  size_t dim_;
  size_t maxCapacity_;
  const InitializerArgs initializerArgs_;

  DataType keyType_;
  DataType valueType_;
  SafeCheckMode safeCheckMode_;
  OptimizerType optimizerType_;
};

} // namespace dyn_emb

#endif // HKV_VARIABLE_H
