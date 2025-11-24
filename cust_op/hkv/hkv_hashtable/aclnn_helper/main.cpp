#include <cstdio>

#define GET_WORKSAPCE_SIZE_FUNC(aclnn_api) aclnn_api##GetWorkspaceSize

void AGetWorkspaceSize()
{
  printf("call AGetWorkspaceSize!\r\n");
}

int main()
{
  GET_WORKSAPCE_SIZE_FUNC(A)();
}