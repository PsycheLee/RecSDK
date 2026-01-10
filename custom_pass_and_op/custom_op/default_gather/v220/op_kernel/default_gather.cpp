#include "kernel_operator.h"
using namespace AscendC;
#define BUFFER_NUM 1
template <typename T>
class CustomGather{
    public:
        __aicore__ inline CustomGather(){}

        __aicore__ inline void init(GM_ADDR id,GM_ADDR table,GM_ADDR output,GM_ADDR workspace){
            pipe.InitBuffer(input_table,1,table_row_copyin*sizeof(DTYPE_TABLE));  
            pipe.InitBuffer(input_id,1,id_column_copyin*sizeof(DTYPE_ID));
            pipe.InitBuffer(output_table,1,table_row*sizeof(DTYPE_TABLE));
	    aGM.SetGlobalBuffer((__gm__ DTYPE_ID *)id,id_column);  //id 
            bGM.SetGlobalBuffer((__gm__ DTYPE_TABLE *)table,table_column*table_row);  // table
            dstDataGm.SetGlobalBuffer((__gm__ DTYPE_TABLE*)output,id_column*table_row); 
        }
        __aicore__ inline void init_para(GM_ADDR tiling){
            GET_TILING_DATA(tilingdata, tiling);
            Block_num = block_num;
            block_id = GetBlockIdx();
            id_column = tilingdata.Idcolumn;
            id_column_copyin = tilingdata.IdColumnCopyin;
            table_column = tilingdata.Tablecolumn;
            table_row = tilingdata.Tablerow;
            table_row_copyin = tilingdata.TableRowCopyin;
	    //compute part means how many row
            min_part_num = tilingdata.MinPartNum;
            if (block_id < min_part_num){
                single_core_compute_part = tilingdata.MinSingleCoreComputePart;
                index_start = single_core_compute_part * block_id;
            } else {
                single_core_compute_part = tilingdata.MaxSingleCoreComputePart;
                index_start = single_core_compute_part * block_id  - min_part_num;
            }
            loopcount = single_core_compute_part;
        }
        __aicore__ inline void process(){
            //copypad relay..
            DataCopyExtParams dataCopyParams{1, table_row * (uint32_t)sizeof(DTYPE_TABLE), 0, 0, 0}; 
            DataCopyPadExtParams<DTYPE_TABLE> dataPadParams{true, 0, 0, 0};

            //最外层只alloc ID ，因为我们的思路是一次性搬完，这样就不需要考虑padding
            LocalTensor<DTYPE_ID>idLocal = input_id.AllocTensor<DTYPE_ID>();
            DataCopy(idLocal,aGM[index_start],id_column_copyin);
            PipeBarrier<PIPE_ALL>();
	    for(int i=0;i<loopcount;i++){
                //第二层 alloc Output Table  单行搬出 normal 版本
	        LocalTensor<DTYPE_TABLE>outLocal = output_table.AllocTensor<T>();  
		int alan = idLocal.GetValue(i);
                if(alan >= 0){
                    LocalTensor<DTYPE_TABLE>tableLocal = input_table.AllocTensor<DTYPE_TABLE>();
                    //DumpTensor(idLocal, 1, single_core_compute_part_nm*block_id+i+1); 
                    DataCopy(tableLocal,bGM[alan*table_row],table_row_copyin);//todo �~T��~P��~P�~U�度32b对�~P
                    input_table.EnQue(tableLocal);
                    tableLocal = input_table.DeQue<DTYPE_TABLE>();
                    Adds(outLocal,tableLocal,(DTYPE_TABLE)(0),table_row_copyin); //zheli 
                    input_table.FreeTensor(tableLocal); //释放 单行的 table
                }else{
                    Duplicate(outLocal, (DTYPE_TABLE)(0), table_row_copyin); 
                }
                output_table.EnQue(outLocal);
                outLocal = output_table.DeQue<DTYPE_TABLE>();

		DataCopyPad(dstDataGm[index_start*table_row+i*table_row],outLocal,dataCopyParams);  // + pad
                output_table.FreeTensor(outLocal);  //释放多行的out table
            }
            input_id.FreeTensor(idLocal); //唯一一次释放
	    //DumpTensor(dstDataGm,5,id_column*table_row);
        }




    private:
        TPipe pipe;
        TQue<TPosition::VECIN,1>input_table;
        TQue<TPosition::VECIN,1>input_id;
        TQue<TPosition::VECOUT,1>output_table;
        GlobalTensor<DTYPE_ID>aGM;
        GlobalTensor<DTYPE_TABLE>bGM,dstDataGm;
        int32_t Block_num,block_id,ubsize,id_column,table_column,table_row,single_core_compute_part,loopcount,table_row_copyin,id_column_copyin,min_part_num, index_start;



};
template <typename T>
/// datacopy + 全载 
class CustomGathera{
    public:
        __aicore__ inline CustomGathera(){}

        __aicore__ inline void init(GM_ADDR id,GM_ADDR table,GM_ADDR output,GM_ADDR workspace){
            pipe.InitBuffer(input_table,1,table_row_copyin*table_column*sizeof(DTYPE_TABLE));
            pipe.InitBuffer(input_id,1,id_column_copyin*sizeof(DTYPE_ID));
            pipe.InitBuffer(output_table,1,single_core_compute_part*table_row*sizeof(DTYPE_TABLE));
            aGM.SetGlobalBuffer((__gm__ DTYPE_ID *)id,id_column);  //id
            bGM.SetGlobalBuffer((__gm__ DTYPE_TABLE *)table,table_column*table_row);  // table
            dstDataGm.SetGlobalBuffer((__gm__ DTYPE_TABLE*)output,id_column*table_row);
        }
        __aicore__ inline void init_para(GM_ADDR tiling){
            GET_TILING_DATA(tilingdata, tiling);
            Block_num = block_num;
            block_id = GetBlockIdx();
            id_column = tilingdata.Idcolumn;
            id_column_copyin = tilingdata.IdColumnCopyin;
            table_column = tilingdata.Tablecolumn;
            table_row = tilingdata.Tablerow;
            table_row_copyin = tilingdata.TableRowCopyin;
            
            min_part_num = tilingdata.MinPartNum;
            if (block_id < min_part_num){
                single_core_compute_part = tilingdata.MinSingleCoreComputePart;
                index_start = single_core_compute_part * block_id;
            } else {
                single_core_compute_part = tilingdata.MaxSingleCoreComputePart;
                index_start = single_core_compute_part * block_id  - min_part_num;
            }
            loopcount = single_core_compute_part;
            //printf("msy_debug---------------single_core_compute_part:%d  table_row: %d    table_row_copyin: %d  block_id: %d   min_part_num: %d\n", single_core_compute_part, table_row, table_row_copyin, block_id, min_part_num);
        }
        __aicore__ inline void process(){

           //最外层只alloc ID ，因为我们的思路是一次性搬完，这样就不需要考虑padding
            LocalTensor<DTYPE_ID>idLocal = input_id.AllocTensor<DTYPE_ID>();
            LocalTensor<DTYPE_TABLE>tableLocal = input_table.AllocTensor<DTYPE_TABLE>();
            LocalTensor<DTYPE_TABLE>outLocal = output_table.AllocTensor<DTYPE_TABLE>();
            DataCopy(tableLocal,bGM,table_row_copyin*table_column);//todo 改搬运长度32b对齐
            DataCopy(idLocal,aGM[index_start],id_column_copyin);
//            printf("msy_debug------------------------id_column_copyin: %d      index_start: %d", id_column_copyin, index_start);
            PipeBarrier<PIPE_ALL>();
//            DumpTensor(idLocal,5,id_column_copyin);
            for(int i=0;i<loopcount;i++){
                int alan = idLocal.GetValue(i);
                if(alan >= 0){
                    Adds(outLocal[i*table_row_copyin],tableLocal[alan*table_row_copyin],(DTYPE_TABLE)(0),table_row_copyin); //zheli
                    
                }else{
                    Duplicate(outLocal[i*table_row_copyin], (DTYPE_TABLE)(0), table_row_copyin);
                }   
            }                
            output_table.EnQue(outLocal);
            outLocal = output_table.DeQue<DTYPE_TABLE>();
            DataCopy(dstDataGm[index_start*table_row],outLocal,single_core_compute_part*table_row);  // + pad
            input_id.FreeTensor(idLocal); //唯一一次释放
            input_table.FreeTensor(tableLocal); //释放 单行的 table
            output_table.FreeTensor(outLocal);  //释放多行的out table
            //DumpTensor(dstDataGm,5,id_column*table_row);
        }
    private:
        TPipe pipe;
        TQue<TPosition::VECIN,1>input_table;
        TQue<TPosition::VECIN,1>input_id;
        TQue<TPosition::VECOUT,1>output_table;
        GlobalTensor<DTYPE_ID>aGM;
        GlobalTensor<DTYPE_TABLE>bGM,dstDataGm;
        int32_t Block_num,block_id,ubsize,id_column,table_column,table_row,single_core_compute_part,loopcount,table_row_copyin,id_column_copyin,min_part_num, index_start;

};

template <typename T>
// datacopy + 单行搬 + 1/2 ub table搬运   
class CustomGatherb{
    public:
        __aicore__ inline CustomGatherb(){}

        __aicore__ inline void init(GM_ADDR id,GM_ADDR table,GM_ADDR output,GM_ADDR workspace){
            pipe.InitBuffer(input_table_total,1,row_in_ub*table_row_copyin*sizeof(DTYPE_TABLE));
            pipe.InitBuffer(input_table,1,table_row_copyin*sizeof(DTYPE_TABLE));
            pipe.InitBuffer(input_id,1,id_column_copyin*sizeof(DTYPE_ID));
            //pipe.InitBuffer(output_table,1,table_row*sizeof(DTYPE_TABLE));            
            pipe.InitBuffer(output_table,1,row_in_ub*table_row*sizeof(DTYPE_TABLE));
            aGM.SetGlobalBuffer((__gm__ DTYPE_ID *)id,id_column);  //id
            bGM.SetGlobalBuffer((__gm__ DTYPE_TABLE *)table,table_column*table_row);  // table
            dstDataGm.SetGlobalBuffer((__gm__ DTYPE_TABLE*)output,id_column*table_row);
        }
        __aicore__ inline void init_para(GM_ADDR tiling){
            GET_TILING_DATA(tilingdata, tiling);
            Block_num = block_num;
            block_id = GetBlockIdx();
            id_column = tilingdata.Idcolumn;
            id_column_copyin = tilingdata.IdColumnCopyin;
            table_column = tilingdata.Tablecolumn;
            table_row = tilingdata.Tablerow;
            table_row_copyin = tilingdata.TableRowCopyin;
            row_in_ub = tilingdata.RowInUb;


            min_part_num = tilingdata.MinPartNum;
            if (block_id < min_part_num){
                single_core_compute_part = tilingdata.MinSingleCoreComputePart;
                index_start = single_core_compute_part * block_id;
                times_copyout = tilingdata.MinTimesCopyOut;
            } else {
                single_core_compute_part = tilingdata.MaxSingleCoreComputePart;
                index_start = single_core_compute_part * block_id  - min_part_num;
                times_copyout = tilingdata.MaxTimesCopyOut;
            }
            loopcount = single_core_compute_part;
	    last_time_copyout = single_core_compute_part % row_in_ub ;
            //printf("msy_debug---------------single_core_compute_part:%d  last_time_copyout: %d  row_in_ub: %d    table_row: %d    table_row_copyin: %d index_start: %d  loop_cout: %d  block_id: %d   min_part_num: %d\n", single_core_compute_part, last_time_copyout, row_in_ub, table_row, table_row_copyin, index_start, loopcount, block_id, min_part_num);
        }
        __aicore__ inline void process(){
            //最外层只alloc ID ，因为我们的思路是一次性搬完，这样就不需要考虑padding
            LocalTensor<DTYPE_ID>idLocal = input_id.AllocTensor<DTYPE_ID>();
            LocalTensor<DTYPE_TABLE> tableLocalTotal = input_table_total.AllocTensor<DTYPE_TABLE>();
            LocalTensor<DTYPE_TABLE>outLocal = output_table.AllocTensor<DTYPE_TABLE>();
            DataCopy(tableLocalTotal,bGM,row_in_ub*table_row_copyin);
            DataCopy(idLocal,aGM[index_start],id_column_copyin);
//            printf("msy_debug------------------------id_column_copyin: %d", id_column_copyin);
            PipeBarrier<PIPE_ALL>();
//            LocalTensor<DTYPE_TABLE>tableLocal = input_table.AllocTensor<DTYPE_TABLE>();
//            DumpTensor(outLocal,5,table_row);
//            printf("msy_debug--------------start_idx: %d     end_idx: %d \n", index_start, index_start + loopcount);
            for(int i=0;i<loopcount;i++){
                //第二层 alloc Output Table  单行搬出 normal 版本
                int alan = idLocal.GetValue(i);
                if(alan >= row_in_ub){
                    DataCopy(outLocal[(i%row_in_ub)*table_row], bGM[alan*table_row_copyin], table_row_copyin);//todo 改搬运长度32b对齐
//                    input_table.EnQue(tableLocal);
//                    tableLocal = input_table.DeQue<DTYPE_TABLE>();
                    //Adds(outLocal,tableLocal,(DTYPE_TABLE)(0),table_row); //zheli
//                    Adds(outLocal[(i%row_in_ub)*table_row],tableLocal,(DTYPE_TABLE)(0),table_row); //zheli
                }else if( alan >= 0 ){
                    //Adds(outLocal,tableLocalTotal[alan*table_row],(DTYPE_TABLE)(0),table_row); //zheli  
                    Adds(outLocal[(i%row_in_ub)*table_row],tableLocalTotal[alan*table_row],(DTYPE_TABLE)(0),table_row); //zheli
                }else if(alan < 0){
                    //Duplicate(outLocal, (DTYPE_TABLE)(0), table_row);
                    Duplicate(outLocal[(i%row_in_ub)*table_row], (DTYPE_TABLE)(0), table_row);
                }

                if(i % row_in_ub == row_in_ub - 1){ 
                    //printf("msy_debug------------------------start to cp ub to gm\n");
                    output_table.EnQue(outLocal);
                    outLocal = output_table.DeQue<DTYPE_TABLE>();
                    //DataCopy(dstDataGm[block_id*single_core_compute_part_nm*table_row+i*table_row_copyin],outLocal,table_row);  // + pad
                    //printf("msy_debug--------------start_idx: %d     counts: %d \n", index_start*table_row+(i/row_in_ub)*row_in_ub*table_row_copyin, row_in_ub*table_row);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(dstDataGm[index_start*table_row+(i/row_in_ub)*row_in_ub*table_row_copyin],outLocal,row_in_ub*table_row);  // + pad
                    PipeBarrier<PIPE_ALL>();
               }
            }
//            input_table.FreeTensor(tableLocal); //释放 单行的 table
            PipeBarrier<PIPE_ALL>();
            output_table.EnQue(outLocal);
            outLocal = output_table.DeQue<DTYPE_TABLE>();
//            printf("msy_debug--------------start_idx: %d     counts: %d \n", index_start*table_row+(single_core_compute_part-last_time_copyout)*table_row, last_time_copyout*table_row);
            DataCopy(dstDataGm[index_start*table_row+(single_core_compute_part-last_time_copyout)*table_row],outLocal,last_time_copyout*table_row);  // have question here todo ************
            //DumpTensor(outLocal,5,last_time_copyout*table_row);
            output_table.FreeTensor(outLocal);  //释放多行的out table
            input_table_total.FreeTensor(tableLocalTotal);
            input_id.FreeTensor(idLocal); //唯一一次释放
            //DumpTensor(dstDataGm,5,table_row);
        }
    private:
        TPipe pipe;
        TQue<TPosition::VECIN,1>input_table;
        TQue<TPosition::VECIN,1>input_id;
        TQue<TPosition::VECIN,1>input_table_total;
        TQue<TPosition::VECOUT,1>output_table;
        GlobalTensor<DTYPE_ID>aGM;
        GlobalTensor<DTYPE_TABLE>bGM,dstDataGm;
        int32_t Block_num,block_id,ubsize,id_column,table_column,table_row,single_core_compute_part,loopcount,table_row_copyin,id_column_copyin,last_time_copyout,row_in_ub,times_copyout,min_part_num,index_start;



};


extern "C" __global__ __aicore__ void default_gather(GM_ADDR id, GM_ADDR table, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    if (TILING_KEY_IS(1)) {
        CustomGathera<DTYPE_TABLE> opp;
        opp.init_para(tiling);
        opp.init(id,table,output,workspace);
        opp.process();
    }
    else if(TILING_KEY_IS(2)){
        CustomGatherb<DTYPE_TABLE> opp;
        opp.init_para(tiling);
        opp.init(id,table,output,workspace);
        opp.process();

    }
    else if(TILING_KEY_IS(3)){
        CustomGather<DTYPE_TABLE> opp;
        opp.init_para(tiling);
        opp.init(id,table,output,workspace);
        opp.process();
    }
}
