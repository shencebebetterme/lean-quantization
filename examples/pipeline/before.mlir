module {
  func.func @main(%codes: tensor<4x8x8xi8>) -> tensor<16x16xi8> {
    %a = stablehlo.transpose %codes, dims = [1, 2, 0] : (tensor<4x8x8xi8>) -> tensor<8x8x4xi8>
    %b = stablehlo.transpose %a, dims = [2, 0, 1] : (tensor<8x8x4xi8>) -> tensor<4x8x8xi8>
    %c = stablehlo.reshape %b : (tensor<4x8x8xi8>) -> tensor<16x16xi8>
    return %c : tensor<16x16xi8>
  }
}
