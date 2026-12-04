#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tpmshx::solver::buffers {

inline std::size_t product(std::size_t first, std::size_t second) {
    if (second && first > std::numeric_limits<std::size_t>::max() / second)
        throw std::invalid_argument("field buffer element count overflows size_t");
    return first * second;
}

template<class T> void require_buffer(const T* pointer, std::size_t count) {
    const auto bytes = product(count, sizeof(T));
    if (!count) return;
    if (!pointer) throw std::invalid_argument("nonempty field buffer is null");
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())
        || address % alignof(T)
        || bytes - 1 > std::numeric_limits<std::uintptr_t>::max() - address)
        throw std::invalid_argument("field buffer address, range or alignment is invalid");
}

inline void message(char* error, std::size_t size, const char* text) noexcept {
    if (!error || !size) return;
    std::size_t index = 0;
    while (index + 1 < size && text[index]) { error[index] = text[index]; ++index; }
    error[index] = '\0';
}

}  // namespace tpmshx::solver::buffers
