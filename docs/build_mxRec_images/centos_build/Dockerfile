# please configure 根据实际情况使用基础镜像
FROM ascendhub.huawei.com/public-ascendhub/centos:7.6.1810

WORKDIR /tmp

COPY ./gcc-7.3.0.tar.gz ./
COPY ./cmake-3.20.6.tar.gz ./
COPY ./ucx-master.zip ./
COPY ./openmpi-4.1.5.tar.gz ./
COPY ./Python-3.7.5.tar.xz ./
COPY ./hdf5-1.10.5.tar.gz ./

COPY ./version.info ./
COPY ./ascend_install.info ./
COPY ./Ascend-cann-toolkit_*.run ./
COPY ./Ascend-cann-kernels-*.run ./
COPY ./npu_bridge-1.15.0-*.whl ./
COPY ./npu_device-2.6.5-*.whl ./
COPY ./Ascend-recsdk-npu-ops*.tar.gz ./

# 根据实际情况选择安装需要的依赖，如果一些依赖不需要可以将对应代码去掉或注释；同时，确保下载的依赖的包名与如下代码中的包名一致，
# 否则在安装对应的依赖时可能出现找不到文件的错误。
# wget -O /etc/yum.repos.d/CentOS-Base.repo https://mirrors.huaweicloud.com/repository/conf/CentOS-7-anon.repo --no-check-certificate
# 1.安装编译环境
RUN mv /etc/yum.repos.d/CentOS-Base.repo /etc/yum.repos.d/CentOS-Base.repo.bak && \
    cp -f ./CentOS-Base.repo /etc/yum.repos.d/ && \
    yum makecache && \
    yum -y install net-tools make wget unzip zlib-devel bzip2 bzip2-devel openssl-devel ncurses-devel openssh-clients \
    openssh-server sqlite-devel openmpi-devel readline-devel tk-devel gdbm-devel db4-devel libpcap-devel xz-devel \
    libffi-devel hdf5-devel patch pciutils lcov vim dos2unix gcc-c++ automake autoconf m4 perl git e2fsprogs sudo libtool && \
    yum clean all && \
    rm -rf /var/cache/yum
# 注：openssh-server为双机训练样例需要，仅单机训练时可去掉

# wget https://mirrors.huaweicloud.com/gnu/gcc/gcc-7.3.0/gcc-7.3.0.tar.gz --no-check-certificate
# 2.安装gcc-7.3.0
RUN source /etc/profile && \
    tar -zxvf gcc-7.3.0.tar.gz && \
    cd gcc-7.3.0 && \
    wget https://mirrors.huaweicloud.com/gnu/gmp/gmp-6.1.0.tar.bz2 --no-check-certificate && \
    wget https://mirrors.huaweicloud.com/gnu/mpfr/mpfr-3.1.4.tar.bz2 --no-check-certificate && \
    wget https://mirrors.huaweicloud.com/gnu/mpc/mpc-1.0.3.tar.gz --no-check-certificate && \
    wget https://mindx.obs.cn-south-1.myhuaweicloud.com/opensource/isl-0.16.1.tar.bz2 --no-check-certificate && \
    sed -i "246s/tar -xf "${ar}"/tar --no-same-owner -xf "${ar}"/" contrib/download_prerequisites && \
    ./contrib/download_prerequisites && \
    ./configure --enable-languages=c,c++ --disable-multilib --with-system-zlib --prefix=/usr/local/gcc7.3.0 && \
    make -j && make -j install && cd .. && \
    find gcc-7.3.0/ -name libstdc++.so.6.0.24 -exec cp {} /lib64/ \; && \
    rm -rf gcc-7.3.0*

ENV LD_LIBRARY_PATH=/usr/local/gcc7.3.0/lib64:$LD_LIBRARY_PATH \
    PATH=/usr/local/gcc7.3.0/bin:$PATH

# wget https://cmake.org/files/v3.20/cmake-3.20.6.tar.gz --no-check-certificate
# 3.安装cmake
RUN source /etc/profile && gcc -v && tar -zxf cmake-3.20.6.tar.gz && \
    cd cmake-3.20.6 && \
    ./bootstrap && make && make install && cd .. && \
    rm -rf cmake-3.20.6*

# 4.安装ucx
RUN source /etc/profile && gcc -v && unzip ucx-master.zip && \
    cd ucx-master && \
    ./autogen.sh && \
    ./contrib/configure-release --prefix=/usr/local/ucx && \
    make && make install && cd .. && \
    rm -rf ucx-master*

# 5.安装openmpi，需要配置ucx
RUN source /etc/profile && gcc -v && tar -zxvf openmpi-4.1.5.tar.gz && \
    cd openmpi-4.1.5 && \
    ./configure --enable-orterun-prefix-by-default --prefix=/usr/local/openmpi --with-ucx=/usr/local/ucx && \
    make -j 16 && make install && cd .. && \
    rm -rf openmpi-4.1.5*
# ./configure --prefix=/usr/local/openmpi CFLAGS="-fPIC" CXXFLAGS="-fPIC" --enable-orterun-prefix-by-default --enable-mpi-cxx --disable-mpi-fortran --with-ucx=/usr/local/ucx
# 将openmpi的库路径永久加入系统动态链接器缓存
#echo "/usr/local/openmpi/lib" | sudo tee /etc/ld.so.conf.d/openmpi-4.1.5.conf \
#sudo ldconfig

ENV LD_LIBRARY_PATH=/usr/local/openmpi/lib:$LD_LIBRARY_PATH \
    PATH=/usr/local/openmpi/bin:$PATH


# find /etc/ -name openssl.cnf -printf "%h\n"
# 6.安装openssl-3.0.17
RUN source /etc/profile && \
    wget https://github.com/openssl/openssl/releases/download/openssl-3.0.17/openssl-3.0.17.tar.gz && \
    gcc -v && tar -zxvf openssl-3.0.17.tar.gz && cd openssl-3.0.17 && \
    ./config --prefix=/usr/local/openssl_3.0.17 --libdir=lib --openssldir=/etc/pki/tls shared zlib && \
    make -j 32 && make install && cd .. && \
    rm -rf openssl-3.0.17*

ENV PATH=/usr/local/openssl_3.0.17/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/openssl_3.0.17/lib:$LD_LIBRARY_PATH

#export PATH=/usr/local/openssl_3.0.17/bin:$PATH \
#export LD_LIBRARY_PATH=/usr/local/openssl_3.0.17/lib:$LD_LIBRARY_PATH



# 6.安装python3.7.5
RUN source /etc/profile && gcc -v && tar -xvf Python-3.7.5.tar.xz && \
    cd Python-3.7.5 && \
    mkdir -p build && cd build && \
    ../configure --enable-shared --prefix=/usr/local/python3.7.5 && \
    make -j && make install && \
    cd ../../ && rm -rf Python-3.7.5* && \
    ldconfig

# find /etc/ -name openssl.cnf -printf "%h\n"
# 安装openssl-3.0.17
RUN source /etc/profile && \
    wget https://github.com/openssl/openssl/releases/download/openssl-3.0.17/openssl-3.0.17.tar.gz && \
    gcc -v && tar -zxvf openssl-3.0.17.tar.gz && cd openssl-3.0.17 && \
    ./config --prefix=/usr/local/openssl_3.0.17 --libdir=lib --openssldir=/etc/pki/tls shared zlib && \
    make -j 32 && make install && cd .. && \
    rm -rf openssl-3.0.17*

ENV PATH=/usr/local/openssl_3.0.17/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/openssl_3.0.17/lib:$LD_LIBRARY_PATH

#export PATH=/usr/local/openssl_3.0.17/bin:$PATH \
#export LD_LIBRARY_PATH=/usr/local/openssl_3.0.17/lib:$LD_LIBRARY_PATH

# 4.安装python3.11.0
RUN source /etc/profile && \
    wget https://mirrors.huaweicloud.com/python/3.11.0/Python-3.11.0.tar.xz && \
    gcc -v && tar -xvf Python-3.11.0.tar.xz && \
    cd Python-3.11.0 && \
    mkdir -p build && cd build && \
    ../configure --prefix=/usr/local/python3.11.0 \
    --config-cache \
    --disable-option-checking \
    --enable-optimizations=yes \
    --enable-shared  \
    --with-openssl=/usr/local/openssl_3.0.17  \
    --with-openssl-rpath=auto && \
    make -j && make install && \
    cd ../../ && rm -rf Python-3.11.0* && \
    ldconfig

ENV PATH=$PATH:/usr/local/python3.11.0/bin \
    LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/python3.11.0/lib










ENV PATH=$PATH:/usr/local/python3.7.5/bin \
    LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/python3.7.5/lib

# 配置python源
RUN mkdir ~/.pip && touch ~/.pip/pip.conf && \
    echo "[global]" > ~/.pip/pip.conf && \
    echo "trusted-host=pypi.douban.com" >> ~/.pip/pip.conf && \
    echo "index-url=http://pypi.douban.com/simple/" >> ~/.pip/pip.conf && \
    echo "timeout=200" >> ~/.pip/pip.conf

# 7.安装hdf5
RUN source /etc/profile && gcc -v && tar -zxvf hdf5-1.10.5.tar.gz && \
    cd hdf5-1.10.5 && \
    ./configure --prefix=/usr/local/hdf5 && \
    make && make install && cd .. && rm -rf hdf5-1.10.5*

ENV CPATH=/usr/local/hdf5/include/:/usr/local/hdf5/lib/

RUN ln -s /usr/local/hdf5/lib/libhdf5.so /usr/lib/libhdf5.so && \
    ln -s /usr/local/hdf5/lib/libhdf5_hl.so /usr/lib/libhdf5_hl.so

# 8.安装python包
# 安装mpi4py时使用该环境变量，安装完成后取消
ENV CC=/usr/lib64/openmpi/bin/mpicc

RUN pip3.7 install -U pip && \
    pip3.7 install numpy && \
    pip3.7 install decorator && \
    pip3.7 install sympy==1.4 && \
    pip3.7 install cffi==1.12.3 && \
    pip3.7 install pyyaml && \
    pip3.7 install pathlib2 && \
    pip3.7 install pandas && \
    pip3.7 install grpcio && \
    pip3.7 install grpcio-tools && \
    pip3.7 install protobuf==3.20.0 && \
    pip3.7 install scipy && \
    pip3.7 install requests && \
    pip3.7 install mpi4py && \
    pip3.7 install scikit-learn && \
    pip3.7 install easydict && \
    pip3.7 install attrs && \
    pip3.7 install pytest==7.1.1 && \
    pip3.7 install pytest-cov==4.1.0 && \
    pip3.7 install pytest-html && \
    pip3.7 install Cython && \
    pip3.7 install h5py==3.1.0 && \
    pip3.7 install funcsigs && \
    pip3.7 install tqdm && \
    pip3.7 install portalocker && \
    rm -rf /root/.cache/pip

RUN unset CC

# 9.设置驱动路径环境变量
ARG ASCEND_BASE=/usr/local/Ascend
ENV LD_LIBRARY_PATH=$ASCEND_BASE/driver/lib64:$ASCEND_BASE/driver/lib64/common:$ASCEND_BASE/driver/lib64/driver:$LD_LIBRARY_PATH

# 10.CANN相关参数
ARG TOOLKIT_PKG=Ascend-cann-toolkit*.run
ARG KERNEL_PKG=Ascend-cann-kernels*.run

# 11.安装ascend-toolkit和kernels算子包
RUN umask 0027 && \
    mkdir -p $ASCEND_BASE/driver && \
    /usr/bin/cp -f version.info $ASCEND_BASE/driver/ && \
    /usr/bin/cp -f ascend_install.info /etc/ && \
    chmod +x $TOOLKIT_PKG && \
    bash $TOOLKIT_PKG --quiet --install --install-path=$ASCEND_BASE && \
    chmod +x $KERNEL_PKG && \
    bash $KERNEL_PKG --quiet --install && \
    source $ASCEND_BASE/ascend-toolkit/set_env.sh && \
    rm -rf /root/.cache/pip && \
    rm -f $TOOLKIT_PKG && \
    rm -f $KERNEL_PKG && \
    rm -rf $ASCEND_BASE/driver && \
    rm -rf /etc/ascend_install.info

# 12.安装tf相关的Python包以及Rec SDK
# 默认构建tf1的镜像，构建tf2镜像自行修改参数
ARG TF_VER=1.15.0
ARG TF1_PLUGIN=npu_bridge-1.15.0-*.whl
ARG TF2_PLUGIN=npu_device-2.6.5-*.whl

RUN pip3.7 install tensorflow==${TF_VER} && \
    pip3.7 install tf_slim && \
    HOROVOD_WITH_MPI=1 HOROVOD_WITH_TENSORFLOW=1 pip3.7 install horovod --no-cache-dir && \
    pip3.7 install $TF1_PLUGIN --force-reinstall && \
    pip3.7 install $TF2_PLUGIN --force-reinstall && \
    tar -zxvf Ascend-recsdk-npu-ops*.tar.gz && \
    pip3.7 install mindxsdk-mxrec/{tf1|tf2}_whl/mx_rec-*.whl --force-reinstall && \
    rm -rf /root/.cache/pip

# 13.清理临时目录
RUN rm -rf ./*