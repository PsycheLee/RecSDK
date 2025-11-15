#include "dynamic_variable_base.h"
#include "mock_hkv_variable.h"
namespace dyn_emb {

std::shared_ptr<DynamicVariableBase> VariableFactory::Create(
      DataType keyType, DataType valueType, EvictStrategy evictType,
      int64_t dim, size_t initCapacity, size_t maxCapacity,
      size_t maxHbmForVectors, size_t maxBucketSize, float maxLoadFactor,
      int blockSize, int ioBlockSize, int deviceId, bool ioByCpu,
      bool useConstantMemory, int reservedKeyStartBit,
      size_t numOfBucketsPerAlloc, const InitializerArgs &initializerArgs,
      const SafeCheckMode safeCheckMode, 
      const OptimizerType optimizerType) {
  // value type float
  std::shared_ptr<DynamicVariableBase> table;
  DISPATCH_INTEGER_DATATYPE_FUNCTION(keyType, keyT, [&] {
    DISPATCH_FLOAT_DATATYPE_FUNCTION(valueType, valueT, [&] {
      DISPATCH_EVICTYPE_FUNCTION(evictType, evictT, [&] {
        table = std::make_shared<HKVVariable<keyT, valueT, evictT>>(
            keyType, valueType, dim, initCapacity, maxCapacity, 
            maxHbmForVectors, maxBucketSize, maxLoadFactor, blockSize, 
            ioBlockSize, deviceId, ioByCpu, useConstantMemory, 
            reservedKeyStartBit, numOfBucketsPerAlloc, initializerArgs, 
            safeCheckMode, optimizerType);
      });
    });
  });
  return table;
}

} // namespace dyn_emb
