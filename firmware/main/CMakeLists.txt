idf_component_register(SRCS "main.cc" "packed_conv.cc"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES esp_driver_uart esp_partition esp_timer spi_flash esp_system heap)
