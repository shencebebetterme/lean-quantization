module {
  func.func @main(%codes: tensor<4x8x8xi8>) -> tensor<16x16xi8> {
    %c = stablehlo.reshape %codes : (tensor<4x8x8xi8>) -> tensor<16x16xi8>
    return %c : tensor<16x16xi8>
  }
}
