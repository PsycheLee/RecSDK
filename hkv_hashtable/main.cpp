
float test_one_api_static(std::shared_ptr<Table>& table, const API_Select api,
                   const size_t dim, const size_t init_capacity,
                   const size_t key_num_per_op, const float load_factor,
                   const float hitrate = 0.6f) {
  uint32_t blockDim = core_num_aiv;

  K* h_keys;
  S* h_scores;
  V* h_vectors;
  bool* h_found;

  CHECK_ACL(aclrtMallocHost((void**)(&h_keys), key_num_per_op * sizeof(K)));
  CHECK_ACL(aclrtMallocHost((void**)(&h_scores), key_num_per_op * sizeof(S)));
  CHECK_ACL(aclrtMallocHost((void**)(&h_vectors), key_num_per_op * sizeof(V) * dim));
  CHECK_ACL(aclrtMallocHost((void**)(&h_found), key_num_per_op * sizeof(bool)));

  CHECK_ACL(aclrtMemset(h_vectors, key_num_per_op * sizeof(V) * dim, 0, key_num_per_op * sizeof(V) * dim));

  K* d_keys;
  S* d_scores_real;
  S* d_scores;
  V* d_vectors;
  V* d_def_val;
  V** d_vectors_ptr;
  bool* d_found;
  K* d_keys_out;

  K* d_evict_keys;
  S* d_evict_scores;

  CHECK_ACL(aclrtMalloc((void**)&d_keys, key_num_per_op * sizeof(K), ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void**)&d_scores_real, key_num_per_op * sizeof(S), ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void**)&d_vectors, key_num_per_op * sizeof(V) * dim, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void**)&d_def_val, key_num_per_op * sizeof(V) * dim, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void**)&d_vectors_ptr, key_num_per_op * sizeof(V*), ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void**)&d_found, key_num_per_op * sizeof(bool), ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void**)&d_keys_out, key_num_per_op * sizeof(K), ACL_MEM_MALLOC_HUGE_FIRST));

  CHECK_ACL(aclrtMalloc((void**)&d_evict_keys, key_num_per_op * sizeof(K), ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void**)&d_evict_scores, key_num_per_op * sizeof(S), ACL_MEM_MALLOC_HUGE_FIRST));

  CHECK_ACL(aclrtMemset(d_vectors, key_num_per_op * sizeof(V) * dim, 1, key_num_per_op * sizeof(V) * dim));
  CHECK_ACL(aclrtMemset(d_def_val, key_num_per_op * sizeof(V) * dim, 2, key_num_per_op * sizeof(V) * dim));
  CHECK_ACL(aclrtMemset(d_vectors_ptr, key_num_per_op * sizeof(V*), 0, key_num_per_op * sizeof(V*)));
  CHECK_ACL(aclrtMemset(d_found, ey_num_per_op * sizeof(bool), 0, key_num_per_op * sizeof(bool)));

  aclrtStream stream = nullptr;
  CHECK_ACL(aclrtCreateStream(&stream));

  constexpr size_t ASCENDC_RESERVED_WORKSPACE = 16 * 1024 * 1024; // 16M预留给AscendC框架
  void* workspace = nullptr;
  CHECK_ACL(aclrtMalloc((void**)&workspace, ASCENDC_RESERVED_WORKSPACE, ACL_MEM_MALLOC_HUGE_FIRST));

  // Init static table
  void *sampledValues = nullptr;
  size_t embeddingDim = dim;
  InitEmbeddingHashTableTilingData init_tiling;
  init_tiling.bucketSize = init_capacity;
  init_tiling.embeddingDim = embeddingDim;
  init_tiling.initializerMode = CONST_MOD;
  init_tiling.constantValue = 0.0f;
  init_tiling.bucketLength = ROUND_UP8(VALUE_OFFSET + embeddingDim * FLOAT_TYPE_BYTES) / 8;
  init_tiling.useThreadDim = 512;

  uint8_t *h_tableHandle;
  uint8_t *d_tableHandle;
  size_t tableHandleSize = sizeof(HashTableHandle);
  CHECK_ACL(aclrtMallocHost((void**)&h_tableHandle, tableHandleSize));
  CHECK_ACL(aclrtMalloc((void**)&d_tableHandle, tableHandleSize, ACL_MEM_MALLOC_HUGE_FIRST));

  uint8_t *d_table;
  size_t tableSize = init_tiling.bucketLength * init_tiling.bucketSize * 8;
  CHECK_ACL(aclrtMalloc((void**)&d_table, tableSize, ACL_MEM_MALLOC_HUGE_FIRST));

  uint8_t *h_tableAddr;
  uint8_t *d_tableAddr;
  size_t tableAddrSize = sizeof(int64_t);
  CHECK_ACL(aclrtMallocHost((void**)&h_tableAddr, tableAddrSize));
  CHECK_ACL(aclrtMalloc((void**)&d_tableAddr, tableAddrSize, ACL_MEM_MALLOC_HUGE_FIRST));

  *(int64_t*)h_tableAddr = reinterpret_cast<int64_t>(d_table);
  CHECK_ACL(aclrtMemcpy(d_tableAddr, tableAddrSize, h_tableAddr, tableAddrSize, ACL_MEMCPY_HOST_TO_DEVICE));

  HashTableHandle *p_tableHandle = (HashTableHandle*)h_tableHandle;
  p_tableHandle->table_addr = reinterpret_cast<int64_t>(d_tableAddr);
  p_tableHandle->size_all = 0;
  p_tableHandle->size_all_noexport = 0;
  p_tableHandle->size_filter = 0;
  p_tableHandle->size_filter_noexport = 0;
  CHECK_ACL(aclrtMemcpy(d_tableHandle, tableHandleSize, h_tableHandle, tableHandleSize, ACL_MEMCPY_HOST_TO_DEVICE));

  aclrtlaunch_init_embedding_hash_table(blockDim, stream, d_tableHandle, sampledValues, workspace, &init_tiling);
  CHECK_ACL(aclrtSynchronizeStream(stream));

  // initialize insert
  uint64_t key_num_init = static_cast<uint64_t>(init_capacity * load_factor);
  uint64_t key_num_remain = key_num_init % key_num_per_op == 0
                            ? key_num_per_op
                            : key_num_init % key_num_per_op;
  int32_t loop_num_init = (key_num_init + key_num_per_op - 1) / key_num_per_op;
  K start = 0UL;
  int global_epoch = 0;
  for (; global_epoch < loop_num_init; global_epoch++) {
    uint64_t key_num_cur_insert =
      global_epoch == loop_num_init - 1 ? key_num_remain : key_num_per_op;
    create_continuous_keys<K, S>(h_keys, h_scores, key_num_cur_insert, start);
    init_value_using_key<K, V>(h_keys, h_vectors, key_num_cur_insert, dim);
    CHECK_ACL(aclrtMemcpy(d_keys, key_num_cur_insert * sizeof(K), h_keys, key_num_cur_insert * sizeof(K), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_vectors, key_num_cur_insert * sizeof(V) * dim, h_vectors, key_num_cur_insert * sizeof(V) * dim, ACL_MEMCPY_HOST_TO_DEVICE));

    LookupOtInsertTilingData lookup_or_insert_tiling;
    lookup_or_insert_tiling.size = init_capacity;
    lookup_or_insert_tiling.embeddingDim = dim;
    lookup_or_insert_tiling.filterFreq = 0;
    lookup_or_insert_tiling.keyNum = key_num_cur_insert;
    lookup_or_insert_tiling.filterMode = 0;
    lookup_or_insert_tiling.defaultKeyOrValue = 0;
    lookup_or_insert_tiling.defaultKey = 0;
    lookup_or_insert_tiling.filterKeyFlag = 0;
    lookup_or_insert_tiling.filterKey = 0;
    lookup_or_insert_tiling.usedThread = 512;
    aclrtlaunch_embedding_hash_table_lookup_or_insert(blockDim, stream, d_tableHandle, d_keys, d_vectors, workspace, &lookup_or_insert_tiling);
    CHECK_ACL(aclrtSynchronizeStream(stream));
  
    start += key_num_cur_insert;
  }

  // warmup
  int key_num_per_op_warmup = 1;
  lookup_or_insert_tiling.keyNum = key_num_per_op_warmup;
  for (int i = 0; i < 9 i++, global_epoch++) {
    switch (api) {
      case API_Select::find: {
        aclrtlaunch_embedding_hash_table_lookup_or_insert(blockDim, stream, d_tableHandle, d_keys, d_vectors, workspace, &lookup_or_insert_tiling);
        CHECK_ACL(aclrtSynchronizeStream(stream));
        break;
      }
      case API_Select::find_ptr:{
        break;
      }
      default: {
        std::cout << "[Unsupport API]\n";
      }
  }
  }
  // find key-value
  size_t find_num = key_num_per_op;
  create_keys_for_hitrate<K, S>(h_keys, nullptr, find_num, hitrate, Hit_Mode::last_insert, start, true/*reset*/);
  CHECK_ACL(aclrtMemcpy(d_keys, find_num * sizeof(K), h_keys, find_num * sizeof(K), ACL_MEMCPY_HOST_TO_DEVICE));

  auto timer = benchmark::Timer<double>();
  global_epoch++;
  switch (api) {
    case API_Select::find: {
      timer.start();
      aclrtlaunch_embedding_hash_table_lookup_or_insert(blockDim, stream, d_tableHandle, d_keys, d_vectors, workspace, &lookup_or_insert_tiling);
      CHECK_ACL(aclrtSynchronizeStream(stream));
      timer.end();
      break;
    }
    case API_Select::find_ptr:{
      break;
    }
    default: {
      std::cout << "[Unsupport API]\n";
    }
  }

  CHECK_ACL(aclrtDestoryStream(stream));

  CHECK_ACL(aclrtFree(d_keys));
  CHECK_ACL(aclrtFree(d_scores_real));
  CHECK_ACL(aclrtFree(d_vectors));
  CHECK_ACL(aclrtFree(d_def_val));
  CHECK_ACL(aclrtFree(d_vectors_ptr));
  CHECK_ACL(aclrtFree(d_found));
  CHECK_ACL(aclrtFree(d_evict_keys));
  CHECK_ACL(aclrtFree(d_evict_scores));

  CHECK_ACL(aclrtFreeHost(h_keys));
  CHECK_ACL(aclrtFreeHost(h_scores));
  CHECK_ACL(aclrtFreeHost(h_vectors))
  CHECK_ACL(aclrtFreeHost(h_found))

  CHECK_ACL(aclrtSynchronizeDevice());

  float througput = key_num_per_op / timer.getResult() / (1024 * 1024 *1024.0f);
  return througput;
}