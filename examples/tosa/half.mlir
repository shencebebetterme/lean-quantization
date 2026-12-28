module attributes {tosa.description = "TOSA FBS Converted", tosa.fbs_version = "1.0.2", tosa.target_env = #tosa.target_env<specification_version = "1.0", level = none, profiles = [pro_int], extensions = []>} {
  func.func @main(%arg0: tensor<256xi8> {tosa.tensor_name = "x"}) -> (tensor<256xi8> {tosa.tensor_name = "layer-9"}) {
    %0 = tosa.const  values(dense<1073741824> : tensor<1xi32>) : () -> tensor<1xi32>
    %1 = tosa.const  values(dense<31> : tensor<1xi8>) : () -> tensor<1xi8>
    %2 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %3 = tosa.const  values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
    %4 = tosa.rescale %arg0, %0, %1, %2, %3 scale32(true) rounding_mode<SINGLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<256xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi32>) -> tensor<256xi32>
    %5 = tosa.const  values(dense<3> : tensor<1xi32>) : () -> tensor<1xi32>
    %6 = tosa.const  values(dense<1> : tensor<1xi32>) : () -> tensor<1xi32>
    %7 = tosa.cast %arg0 input_unsigned(false) : (tensor<256xi8>) -> tensor<256xi32>
    %8 = tosa.bitwise_and %7, %5 : (tensor<256xi32>, tensor<1xi32>) -> tensor<256xi32>
    %9 = tosa.equal %8, %6 : (tensor<256xi32>, tensor<1xi32>) -> tensor<256xi1>
    %10 = tosa.const  values(dense<-1> : tensor<1xi32>) : () -> tensor<1xi32>
    %11 = tosa.const  values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
    %12 = tosa.select %9, %10, %11 : (tensor<256xi1>, tensor<1xi32>, tensor<1xi32>) -> tensor<256xi32>
    %13 = tosa.add %4, %12 : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi32>
    %14 = tosa.const  values(dense<127> : tensor<1xi32>) : () -> tensor<1xi32>
    %15 = tosa.minimum %13, %14 : (tensor<256xi32>, tensor<1xi32>) -> tensor<256xi32>
    %16 = tosa.const  values(dense<-128> : tensor<1xi32>) : () -> tensor<1xi32>
    %17 = tosa.maximum %15, %16 : (tensor<256xi32>, tensor<1xi32>) -> tensor<256xi32>
    %18 = tosa.cast %17 input_unsigned(false) : (tensor<256xi32>) -> tensor<256xi8>
    return %18 : tensor<256xi8>
  }
}
